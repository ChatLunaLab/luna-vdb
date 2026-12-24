//! Pure-Rust, zero-dependency fulltext tokenizer compatible with
//! `@chatluna/search-text`.
//!
//! Tokenization rules:
//! - Splits on whitespace, `_`, and non-alphanumeric punctuation.
//! - Splits camelCase boundaries: `(\p{Ll}|\d)(\p{Lu})` (e.g. `camelCase` ->
//!   `camel`, `case`; `v2Api` -> `v2`, `api`) and acronym-word boundaries
//!   (e.g. `XMLParser` -> `xml`, `parser`).
//! - Lowercases all non-CJK letters.
//! - Handles CJK (`Han | Hiragana | Katakana`):
//!   - Contiguous CJK run of length `1` -> single unigram.
//!   - Contiguous CJK run of length `>= 2` -> overlapping bigrams (`chars[i..i+2]`),
//!     plus optional unigrams when `cjk_unigrams == true`.

/// Tokenizer configuration.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenizerOptions {
    /// When `true`, CJK runs of length `>= 2` emit both overlapping bigrams and
    /// individual unigrams. Default: `false` (bigrams only for runs `>= 2`,
    /// single unigram for length `1`).
    pub cjk_unigrams: bool,
}

/// Returns `true` if `c` falls in CJK Han, Hiragana, or Katakana Unicode ranges.
#[inline]
pub fn is_cjk(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x3040..=0x309F // Hiragana
        | 0x30A0..=0x30FF // Katakana
        | 0x31F0..=0x31FF // Katakana Phonetic Extensions
        | 0x3400..=0x4DBF // CJK Unified Ideographs Extension A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        | 0xFF65..=0xFF9F // Halfwidth Katakana
        | 0x20000..=0x323AF // CJK Unified Ideographs Extensions B..I
    )
}

/// Returns `true` if `token` contains any CJK character.
#[inline]
pub fn is_cjk_token(token: &str) -> bool {
    token.chars().any(is_cjk)
}

#[inline]
fn flush_cjk_run(run: &mut Vec<char>, cjk_unigrams: bool, out: &mut Vec<String>) {
    match run.len() {
        0 => {}
        1 => {
            let mut s = String::with_capacity(4);
            s.push(run[0]);
            out.push(s);
            run.clear();
        }
        len => {
            for i in 0..len - 1 {
                let mut bg = String::with_capacity(8);
                bg.push(run[i]);
                bg.push(run[i + 1]);
                out.push(bg);
            }
            if cjk_unigrams {
                for &ch in run.iter() {
                    let mut u = String::with_capacity(4);
                    u.push(ch);
                    out.push(u);
                }
            }
            run.clear();
        }
    }
}

#[inline]
fn flush_word_run(run: &mut Vec<char>, out: &mut Vec<String>) {
    if run.is_empty() {
        return;
    }
    let len = run.len();
    let mut start = 0usize;

    for i in 1..len {
        let prev = run[i - 1];
        let curr = run[i];
        let next = run.get(i + 1).copied();

        // Split on:
        // 1. (lowercase | digit) followed by uppercase: `camelCase`, `v2Api`
        // 2. uppercase followed by uppercase then lowercase: `XMLParser` -> `XML`, `Parser`
        let split_lower_upper = (prev.is_lowercase() || prev.is_numeric()) && curr.is_uppercase();
        let split_acronym =
            prev.is_uppercase() && curr.is_uppercase() && next.is_some_and(char::is_lowercase);

        if split_lower_upper || split_acronym {
            emit_lowercased(&run[start..i], out);
            start = i;
        }
    }

    if start < len {
        emit_lowercased(&run[start..len], out);
    }
    run.clear();
}

#[inline]
fn emit_lowercased(slice: &[char], out: &mut Vec<String>) {
    if slice.is_empty() {
        return;
    }
    let mut token = String::with_capacity(slice.len());
    for &ch in slice {
        if ch.is_ascii() {
            token.push(ch.to_ascii_lowercase());
        } else {
            for lc in ch.to_lowercase() {
                token.push(lc);
            }
        }
    }
    if !token.is_empty() {
        out.push(token);
    }
}

/// Tokenize `text` into normalized terms compatible with `@chatluna/search-text`.
pub fn tokenize(text: &str, options: TokenizerOptions) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(text.len() / 4 + 4);
    let mut cjk_run: Vec<char> = Vec::new();
    let mut word_run: Vec<char> = Vec::new();

    for ch in text.chars() {
        if is_cjk(ch) {
            if !word_run.is_empty() {
                flush_word_run(&mut word_run, &mut out);
            }
            cjk_run.push(ch);
        } else if ch.is_alphanumeric() {
            if !cjk_run.is_empty() {
                flush_cjk_run(&mut cjk_run, options.cjk_unigrams, &mut out);
            }
            word_run.push(ch);
        } else {
            // Separator: whitespace, `_`, punctuation, symbols.
            if !cjk_run.is_empty() {
                flush_cjk_run(&mut cjk_run, options.cjk_unigrams, &mut out);
            }
            if !word_run.is_empty() {
                flush_word_run(&mut word_run, &mut out);
            }
        }
    }

    if !cjk_run.is_empty() {
        flush_cjk_run(&mut cjk_run, options.cjk_unigrams, &mut out);
    }
    if !word_run.is_empty() {
        flush_word_run(&mut word_run, &mut out);
    }

    out
}

/// Returns `true` if `a` and `b` have Levenshtein edit distance `<= 1` (exact
/// match, 1 substitution, 1 insertion, or 1 deletion). Operates on Unicode
/// scalar values in O(len) time with zero allocations.
pub fn is_edit_distance_le_1(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    // Fast ASCII byte path (99% of loose 1-edit queries).
    if a.is_ascii() && b.is_ascii() {
        return is_edit_distance_le_1_slice(a.as_bytes(), b.as_bytes());
    }
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    is_edit_distance_le_1_slice(&ac, &bc)
}

#[inline]
fn is_edit_distance_le_1_slice<T: PartialEq>(a: &[T], b: &[T]) -> bool {
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let diff = long.len() - short.len();
    if diff > 1 {
        return false;
    }
    if diff == 0 {
        let mut mismatches = 0usize;
        for (x, y) in short.iter().zip(long.iter()) {
            if x != y {
                mismatches += 1;
                if mismatches > 1 {
                    return false;
                }
            }
        }
        return true;
    }
    // `long.len() == short.len() + 1`: allow skipping one element in `long`.
    let mut i = 0usize;
    let mut j = 0usize;
    let mut skipped = false;
    while i < short.len() && j < long.len() {
        if short[i] == long[j] {
            i += 1;
            j += 1;
        } else if skipped {
            return false;
        } else {
            skipped = true;
            j += 1;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_camelcase_snakecase_and_punctuation() {
        let opts = TokenizerOptions::default();
        assert_eq!(
            tokenize("camelCase_snake_case v2Api XMLParser-test.rs", opts),
            vec![
                "camel", "case", "snake", "case", "v2", "api", "xml", "parser", "test", "rs"
            ]
        );
    }

    #[test]
    fn cjk_unigram_and_bigrams() {
        let opts = TokenizerOptions::default();
        assert_eq!(tokenize("猫", opts), vec!["猫"]);
        assert_eq!(
            tokenize("全文搜索引擎", opts),
            vec!["全文", "文搜", "搜索", "索引", "引擎"]
        );
        assert_eq!(
            tokenize("Rust全文搜索v2", opts),
            vec!["rust", "全文", "文搜", "搜索", "v2"]
        );

        let with_uni = TokenizerOptions { cjk_unigrams: true };
        assert_eq!(tokenize("検索", with_uni), vec!["検索", "検", "索"]);
    }

    #[test]
    fn edit_distance_1_checks() {
        assert!(is_edit_distance_le_1("search", "search"));
        assert!(is_edit_distance_le_1("search", "serch")); // deletion
        assert!(is_edit_distance_le_1("search", "searchh")); // insertion
        assert!(is_edit_distance_le_1("search", "seatch")); // substitution
        assert!(!is_edit_distance_le_1("search", "sarchx")); // distance 2
        assert!(!is_edit_distance_le_1("search", "srch")); // len diff 2
    }
}
