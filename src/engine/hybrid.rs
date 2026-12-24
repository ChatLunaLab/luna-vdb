//! Hybrid score fusion combining dense vector rankings with sparse BM25F
//! fulltext rankings.
//!
//! Supports:
//! - **Reciprocal Rank Fusion (RRF)**: scale-invariant, rank-based fusion
//!   `score = w_vec / (k + rank_vec + 1) + w_txt / (k + rank_txt + 1)`.
//! - **Linear Combination**: normalizes vector distances and BM25F scores into
//!   `[0, 1]` and computes `alpha * vec_sim + (1 - alpha) * text_sim`.

use std::collections::HashMap;

use crate::engine::types::Distance;

/// Fusion strategy for combining vector and fulltext rankings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FusionMethod {
    /// Reciprocal Rank Fusion (default: `k = 60.0`, equal weights `1.0`).
    Rrf {
        k: f32,
        vector_weight: f32,
        text_weight: f32,
    },
    /// Linear blend `alpha * norm_vector + (1 - alpha) * norm_text`.
    Linear { alpha: f32, metric: Distance },
}

impl Default for FusionMethod {
    fn default() -> Self {
        Self::Rrf {
            k: 60.0,
            vector_weight: 1.0,
            text_weight: 1.0,
        }
    }
}

/// A single ranked item from either the vector or fulltext retriever.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredId {
    pub id: String,
    pub score: f32,
}

impl ScoredId {
    pub fn new(id: impl Into<String>, score: f32) -> Self {
        Self {
            id: id.into(),
            score,
        }
    }
}

/// One fused hybrid result.
#[derive(Debug, Clone, PartialEq)]
pub struct HybridHit {
    pub id: String,
    pub score: f32,
    pub vector_score: Option<f32>,
    pub text_score: Option<f32>,
}

/// Normalize a list of vector hit scores to `[0, 1]` where larger = better.
fn normalize_vector_scores(hits: &[ScoredId], metric: Distance) -> Vec<f32> {
    if hits.is_empty() {
        return Vec::new();
    }
    match metric {
        Distance::Cosine => hits
            .iter()
            .map(|h| {
                if !h.score.is_finite() {
                    return 0.0;
                }
                // Cosine distance in luna-vdb is `1 - cos(u, v)` in `[0, 2]`.
                (1.0 - h.score * 0.5).clamp(0.0, 1.0)
            })
            .collect(),
        Distance::Euclidean => hits
            .iter()
            .map(|h| {
                if !h.score.is_finite() {
                    return 0.0;
                }
                // Monotonic bounded similarity in `(0, 1]`: `d = 0 -> 1.0`.
                1.0 / (1.0 + h.score.max(0.0))
            })
            .collect(),
        Distance::DotProduct => {
            // Dot product is unbounded and larger = closer; min-max normalize.
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for h in hits {
                if h.score.is_finite() {
                    if h.score < min_v {
                        min_v = h.score;
                    }
                    if h.score > max_v {
                        max_v = h.score;
                    }
                }
            }
            let span = max_v - min_v;
            if !span.is_finite() || span <= f32::EPSILON {
                return hits
                    .iter()
                    .map(|h| if h.score.is_finite() { 1.0 } else { 0.0 })
                    .collect();
            }
            hits.iter()
                .map(|h| {
                    if !h.score.is_finite() {
                        0.0
                    } else {
                        ((h.score - min_v) / span).clamp(0.0, 1.0)
                    }
                })
                .collect()
        }
    }
}

/// Normalize BM25F text scores (`>= 0`, larger = better) to `[0, 1]`.
fn normalize_text_scores(hits: &[ScoredId]) -> Vec<f32> {
    if hits.is_empty() {
        return Vec::new();
    }
    let mut max_s = 0.0f32;
    for h in hits {
        if h.score.is_finite() && h.score > max_s {
            max_s = h.score;
        }
    }
    if max_s <= 0.0 {
        return vec![0.0; hits.len()];
    }
    hits.iter()
        .map(|h| {
            if !h.score.is_finite() || h.score <= 0.0 {
                0.0
            } else {
                (h.score / max_s).clamp(0.0, 1.0)
            }
        })
        .collect()
}

struct Accumulator {
    score: f32,
    vector_score: Option<f32>,
    text_score: Option<f32>,
}

/// Fuse ranked vector hits and fulltext hits using `fusion`, returning
/// `hits[offset..offset + top_k]` sorted deterministically by `(score desc, id asc)`.
pub fn fuse_rankings(
    vector_hits: &[ScoredId],
    text_hits: &[ScoredId],
    fusion: FusionMethod,
    top_k: usize,
    offset: usize,
) -> Vec<HybridHit> {
    if top_k == 0 || (vector_hits.is_empty() && text_hits.is_empty()) {
        return Vec::new();
    }

    let mut map: HashMap<&str, Accumulator> =
        HashMap::with_capacity(vector_hits.len().saturating_add(text_hits.len()));

    match fusion {
        FusionMethod::Rrf {
            k,
            vector_weight,
            text_weight,
        } => {
            let k_safe = if k.is_finite() && k > 0.0 { k } else { 60.0 };
            let vw = if vector_weight.is_finite() {
                vector_weight.max(0.0)
            } else {
                1.0
            };
            let tw = if text_weight.is_finite() {
                text_weight.max(0.0)
            } else {
                1.0
            };

            let mut rank = 0usize;
            for hit in vector_hits {
                let entry = map.entry(hit.id.as_str()).or_insert(Accumulator {
                    score: 0.0,
                    vector_score: None,
                    text_score: None,
                });
                if entry.vector_score.is_none() {
                    entry.vector_score = Some(hit.score);
                    entry.score += vw / (k_safe + (rank as f32) + 1.0);
                    rank += 1;
                }
            }

            let mut trank = 0usize;
            for hit in text_hits {
                let entry = map.entry(hit.id.as_str()).or_insert(Accumulator {
                    score: 0.0,
                    vector_score: None,
                    text_score: None,
                });
                if entry.text_score.is_none() {
                    entry.text_score = Some(hit.score);
                    entry.score += tw / (k_safe + (trank as f32) + 1.0);
                    trank += 1;
                }
            }
        }
        FusionMethod::Linear { alpha, metric } => {
            let a = if alpha.is_finite() {
                alpha.clamp(0.0, 1.0)
            } else {
                0.5
            };
            let vec_norm = normalize_vector_scores(vector_hits, metric);
            let txt_norm = normalize_text_scores(text_hits);

            for (hit, &nv) in vector_hits.iter().zip(&vec_norm) {
                let entry = map.entry(hit.id.as_str()).or_insert(Accumulator {
                    score: 0.0,
                    vector_score: None,
                    text_score: None,
                });
                if entry.vector_score.is_none() {
                    entry.vector_score = Some(hit.score);
                    entry.score += a * nv;
                }
            }

            for (hit, &nt) in text_hits.iter().zip(&txt_norm) {
                let entry = map.entry(hit.id.as_str()).or_insert(Accumulator {
                    score: 0.0,
                    vector_score: None,
                    text_score: None,
                });
                if entry.text_score.is_none() {
                    entry.text_score = Some(hit.score);
                    entry.score += (1.0 - a) * nt;
                }
            }
        }
    }

    let mut fused: Vec<HybridHit> = map
        .into_iter()
        .map(|(id, acc)| HybridHit {
            id: id.to_string(),
            score: acc.score,
            vector_score: acc.vector_score,
            text_score: acc.text_score,
        })
        .collect();

    fused.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));

    if offset >= fused.len() {
        return Vec::new();
    }
    let end = offset.saturating_add(top_k).min(fused.len());
    fused.drain(offset..end).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrf_fuses_and_breaks_ties_deterministically() {
        let vec_hits = vec![
            ScoredId::new("a", 0.1),
            ScoredId::new("b", 0.2),
            ScoredId::new("c", 0.3),
        ];
        let text_hits = vec![
            ScoredId::new("b", 9.0),
            ScoredId::new("d", 7.0),
            ScoredId::new("a", 5.0),
        ];

        let res = fuse_rankings(&vec_hits, &text_hits, FusionMethod::default(), 10, 0);
        // "b": 1/62 + 1/61, "a": 1/61 + 1/63 => b > a > d (1/62) > c (1/63)
        let ids: Vec<&str> = res.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(ids, vec!["b", "a", "d", "c"]);
        assert_eq!(res[0].vector_score, Some(0.2));
        assert_eq!(res[0].text_score, Some(9.0));
        assert_eq!(res[2].vector_score, None);
        assert_eq!(res[2].text_score, Some(7.0));
    }

    #[test]
    fn linear_cosine_and_pagination() {
        let vec_hits = vec![
            ScoredId::new("a", 0.0), // sim = 1.0
            ScoredId::new("b", 1.0), // sim = 0.5
        ];
        let text_hits = vec![
            ScoredId::new("b", 10.0), // sim = 1.0
            ScoredId::new("c", 5.0),  // sim = 0.5
        ];

        let res = fuse_rankings(
            &vec_hits,
            &text_hits,
            FusionMethod::Linear {
                alpha: 0.4,
                metric: Distance::Cosine,
            },
            2,
            0,
        );
        // b: 0.4*0.5 + 0.6*1.0 = 0.8
        // a: 0.4*1.0 + 0.0 = 0.4
        // c: 0.0 + 0.6*0.5 = 0.3
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].id, "b");
        assert!((res[0].score - 0.8).abs() < 1e-6);
        assert_eq!(res[1].id, "a");
        assert!((res[1].score - 0.4).abs() < 1e-6);

        let page2 = fuse_rankings(
            &vec_hits,
            &text_hits,
            FusionMethod::Linear {
                alpha: 0.4,
                metric: Distance::Cosine,
            },
            2,
            1,
        );
        assert_eq!(page2.len(), 2);
        assert_eq!(page2[0].id, "a");
        assert_eq!(page2[1].id, "c");
    }
}
