'use strict'

const fs = require('node:fs')

function popcountBytes(bytes) {
  let total = 0
  for (let i = 0; i < bytes.length; i += 1) {
    let b = bytes[i]
    while (b !== 0) {
      b &= b - 1
      total += 1
    }
  }
  return total
}

function makeFdReader(fd) {
  return (offset, dst) => {
    let total = 0
    while (total < dst.length) {
      const n = fs.readSync(fd, dst, total, dst.length - total, offset + total)
      if (n <= 0) break
      total += n
    }
    return total
  }
}

function luceneIdf(totalDocs, df) {
  if (totalDocs <= 0) return 0
  const num = Math.max(0.5, totalDocs - df + 0.5)
  const den = df + 0.5
  return Math.log(1 + num / den)
}

/**
 * Per-namespace fulltext runtime combining an in-memory MemSegment
 * (`LunaFulltext`) with an ordered list of immutable paged `LFS1` segments
 * (`LunaPagedSegment` over open file descriptors + `.del` tombstone bitsets).
 *
 * Shared by both `worker-thread.cjs` (worker mode) and `store.cjs` (local mode).
 */
class FtNamespaceRuntime {
  /**
   * @param {object} binding  WASM binding (`{ LunaFulltext, LunaPagedSegment, fuseRankings }`)
   * @param {{ cjkUnigrams?: boolean, cacheBytes?: number }} [options]
   */
  constructor(binding, options = {}) {
    this._binding = binding
    this._cjkUnigrams = Boolean(options.cjkUnigrams)
    this._cacheBytes = typeof options.cacheBytes === 'number' && options.cacheBytes > 0
      ? options.cacheBytes
      : 2 * 1024 * 1024
    this._mem = new binding.LunaFulltext({ cjkUnigrams: this._cjkUnigrams })
    /**
     * @type {Array<{
     *   id: number,
     *   filePath: string,
     *   fd: number,
     *   fileLen: number,
     *   reader: any,
     *   docCount: number,
     *   deleted: Uint8Array,
     *   deletedCount: number,
     * }>}
     */
    this._segments = []
  }

  _openSegmentEntry(spec) {
    const fd = fs.openSync(spec.filePath, 'r')
    try {
      const fileLen = fs.fstatSync(fd).size
      const reader = new this._binding.LunaPagedSegment(
        fileLen,
        makeFdReader(fd),
        this._cacheBytes,
      )
      const docCount = reader.docCount()
      const delByteLen = Math.ceil(docCount / 8)
      let deleted = new Uint8Array(delByteLen)
      if (spec.delPath && fs.existsSync(spec.delPath)) {
        const raw = fs.readFileSync(spec.delPath)
        deleted.set(raw.subarray(0, delByteLen))
      }
      const deletedCount = popcountBytes(deleted)
      return {
        id: spec.id,
        filePath: spec.filePath,
        fd,
        fileLen,
        reader,
        docCount,
        deleted,
        deletedCount,
      }
    } catch (error) {
      try {
        fs.closeSync(fd)
      } catch {}
      throw error
    }
  }

  _closeSegments() {
    for (const seg of this._segments) {
      try {
        seg.reader.free()
      } catch {}
      try {
        fs.closeSync(seg.fd)
      } catch {}
    }
    this._segments = []
  }

  _markDeletedInSeg(seg, docId) {
    const byteIdx = docId >>> 3
    const mask = 1 << (docId & 7)
    if (byteIdx >= seg.deleted.length) return false
    if ((seg.deleted[byteIdx] & mask) !== 0) return false
    seg.deleted[byteIdx] |= mask
    seg.deletedCount += 1
    return true
  }

  _totalsSummary() {
    const memStats = this._mem.stats()
    let segLive = 0
    let segDocs = 0
    let segDeleted = 0
    for (const seg of this._segments) {
      segDocs += seg.docCount
      segDeleted += seg.deletedCount
      segLive += seg.docCount - seg.deletedCount
    }
    return {
      count: memStats.count + segLive,
      docCount: memStats.docCount + segDocs,
      deleted: memStats.deleted + segDeleted,
      memDocs: memStats.count,
      segmentCount: this._segments.length,
    }
  }

  /**
   * Open existing immutable segments and replay any uncommitted WAL entries.
   * @param {Array<{ id: number, filePath: string, delPath?: string }>} segmentSpecs
   * @param {Array<{ op: 'upsert' | 'remove', items?: any[], ids?: string[] }>} walOps
   */
  open(segmentSpecs = [], walOps = []) {
    this._closeSegments()
    this._mem.clear()

    for (const spec of segmentSpecs) {
      this._segments.push(this._openSegmentEntry(spec))
    }

    const dirtySegIds = new Set()
    for (const entry of walOps) {
      if (!entry || typeof entry !== 'object') continue
      if (entry.op === 'upsert' && Array.isArray(entry.items) && entry.items.length > 0) {
        for (const item of entry.items) {
          if (!item || typeof item.id !== 'string') continue
          for (const seg of this._segments) {
            const docId = seg.reader.findDocId(item.id)
            if (docId !== undefined && this._markDeletedInSeg(seg, docId)) {
              dirtySegIds.add(seg.id)
            }
          }
        }
        this._mem.upsert(entry.items)
      } else if (entry.op === 'remove' && Array.isArray(entry.ids) && entry.ids.length > 0) {
        this._mem.remove(entry.ids)
        for (const id of entry.ids) {
          if (typeof id !== 'string') continue
          for (const seg of this._segments) {
            const docId = seg.reader.findDocId(id)
            if (docId !== undefined && this._markDeletedInSeg(seg, docId)) {
              dirtySegIds.add(seg.id)
            }
          }
        }
      }
    }

    return {
      ...this._totalsSummary(),
      dirtyDels: this._collectDirtyDels(dirtySegIds),
    }
  }

  _collectDirtyDels(dirtySegIds) {
    if (dirtySegIds.size === 0) return []
    const out = []
    for (const seg of this._segments) {
      if (dirtySegIds.has(seg.id)) {
        out.push({
          segId: seg.id,
          deletedCount: seg.deletedCount,
          bytes: seg.deleted.slice(),
        })
      }
    }
    return out
  }

  upsert(items) {
    const dirtySegIds = new Set()
    for (let i = 0; i < items.length; i += 1) {
      const id = items[i].id
      for (let s = 0; s < this._segments.length; s += 1) {
        const seg = this._segments[s]
        const docId = seg.reader.findDocId(id)
        if (docId !== undefined && this._markDeletedInSeg(seg, docId)) {
          dirtySegIds.add(seg.id)
        }
      }
    }
    this._mem.upsert(items)
    return {
      ...this._totalsSummary(),
      dirtyDels: this._collectDirtyDels(dirtySegIds),
    }
  }

  remove(ids) {
    let removed = this._mem.remove(ids)
    const dirtySegIds = new Set()
    for (let i = 0; i < ids.length; i += 1) {
      const id = ids[i]
      for (let s = 0; s < this._segments.length; s += 1) {
        const seg = this._segments[s]
        const docId = seg.reader.findDocId(id)
        if (docId !== undefined && this._markDeletedInSeg(seg, docId)) {
          dirtySegIds.add(seg.id)
          removed += 1
        }
      }
    }
    return {
      removed,
      ...this._totalsSummary(),
      dirtyDels: this._collectDirtyDels(dirtySegIds),
    }
  }

  /**
   * Cross-segment BM25F search with global `df` & `avgdl` aggregation,
   * loose expansion, dynamic per-field `boost`, and `#1135` structured `filter`.
   */
  search(query, options = {}) {
    const topK = options && options.topK !== undefined ? options.topK : 10
    const offset = options && options.offset !== undefined ? options.offset : 0
    if (topK === 0) return []

    const summary = this._totalsSummary()
    const totalDocs = summary.count
    if (totalDocs === 0) return []

    const expandOpts = {
      loose: Boolean(options && options.loose),
      cjkUnigrams: options && options.cjkUnigrams !== undefined
        ? Boolean(options.cjkUnigrams)
        : this._cjkUnigrams,
      queryTokens: options && options.queryTokens ? options.queryTokens : undefined,
    }

    // 1. Expand query terms across MemSegment + all immutable segments.
    const termWeights = new Map()
    const mergeExpanded = (list) => {
      for (let i = 0; i < list.length; i += 1) {
        const { term, weight } = list[i]
        const prev = termWeights.get(term)
        if (prev === undefined || weight > prev) {
          termWeights.set(term, weight)
        }
      }
    }

    if (this._mem.len() > 0) {
      mergeExpanded(this._mem.expandTerms(query, expandOpts))
    }
    for (let s = 0; s < this._segments.length; s += 1) {
      const seg = this._segments[s]
      if (seg.docCount - seg.deletedCount <= 0) continue
      mergeExpanded(seg.reader.expandTerms(query, expandOpts))
    }

    if (termWeights.size === 0) return []

    const terms = Array.from(termWeights.keys())

    // 2. Aggregate global field totals & global avgdl.
    const fieldTotals = Object.create(null)
    const addTotals = (totalsObj) => {
      const keys = Object.keys(totalsObj)
      for (let i = 0; i < keys.length; i += 1) {
        const k = keys[i]
        fieldTotals[k] = (fieldTotals[k] || 0) + totalsObj[k]
      }
    }
    if (this._mem.len() > 0) {
      addTotals(this._mem.fieldTotals())
    }
    for (let s = 0; s < this._segments.length; s += 1) {
      addTotals(this._segments[s].reader.fieldTotals())
    }

    const globalAvgdl = {}
    for (const k of Object.keys(fieldTotals)) {
      globalAvgdl[k] = Math.max(1, fieldTotals[k] / totalDocs)
    }

    // 3. Aggregate global DF & Lucene non-negative IDF.
    const globalDf = new Uint32Array(terms.length)
    if (this._mem.len() > 0) {
      const memDf = this._mem.termDf(terms)
      for (let i = 0; i < terms.length; i += 1) {
        globalDf[i] += memDf[i]
      }
    }
    for (let s = 0; s < this._segments.length; s += 1) {
      const segDf = this._segments[s].reader.termDf(terms)
      for (let i = 0; i < terms.length; i += 1) {
        globalDf[i] += segDf[i]
      }
    }

    const globalTerms = []
    for (let i = 0; i < terms.length; i += 1) {
      if (globalDf[i] > 0) {
        const term = terms[i]
        globalTerms.push({
          term,
          weight: termWeights.get(term),
          idf: luceneIdf(totalDocs, globalDf[i]),
        })
      }
    }
    if (globalTerms.length === 0) return []

    // 4. Score MemSegment + each immutable segment with offset=0, topK=needed.
    const needed = offset + topK
    const segSearchOpts = {
      ...options,
      topK: needed,
      offset: 0,
      cjkUnigrams: expandOpts.cjkUnigrams,
    }

    const hitMap = new Map()
    const ingestHits = (hits) => {
      for (let i = 0; i < hits.length; i += 1) {
        const h = hits[i]
        const prev = hitMap.get(h.id)
        if (!prev || h.score > prev.score) {
          hitMap.set(h.id, h)
        }
      }
    }

    if (this._mem.len() > 0) {
      ingestHits(this._mem.searchWithGlobalStats(globalTerms, globalAvgdl, segSearchOpts))
    }
    for (let s = 0; s < this._segments.length; s += 1) {
      const seg = this._segments[s]
      if (seg.docCount - seg.deletedCount <= 0) continue
      const delArg = seg.deletedCount > 0 ? seg.deleted : undefined
      ingestHits(
        seg.reader.searchWithGlobalStats(globalTerms, globalAvgdl, segSearchOpts, delArg),
      )
    }

    const merged = Array.from(hitMap.values())
    merged.sort((a, b) => {
      if (b.score !== a.score) return b.score - a.score
      return a.id < b.id ? -1 : a.id > b.id ? 1 : 0
    })

    if (offset >= merged.length) return []
    return merged.slice(offset, offset + topK)
  }

  /**
   * Serialize the current MemSegment to an `LFS1` `Uint8Array` and clear `mem`.
   */
  flushMem() {
    if (this._mem.len() === 0) {
      return { bytes: new Uint8Array(0), docCount: 0 }
    }
    const docCount = this._mem.len()
    const bytes = this._mem.serialize()
    this._mem.clear()
    return { bytes, docCount }
  }

  /**
   * Attach a newly written immutable `LFS1` segment file.
   */
  attachSegment(spec) {
    const entry = this._openSegmentEntry(spec)
    this._segments.push(entry)
    return this._totalsSummary()
  }

  /**
   * Streaming K-way merge over all currently open immutable segments,
   * dropping tombstoned docs and returning compacted `LFS1` bytes.
   */
  mergeAllSegments() {
    if (this._segments.length === 0) {
      return { bytes: new Uint8Array(0), docCount: 0 }
    }
    const fileLens = this._segments.map((s) => s.fileLen)
    const readFns = this._segments.map((s) => makeFdReader(s.fd))
    const deletedBitsets = this._segments.map((s) => (s.deletedCount > 0 ? s.deleted : undefined))
    let liveTotal = 0
    for (const s of this._segments) {
      liveTotal += s.docCount - s.deletedCount
    }
    const bytes = this._binding.LunaPagedSegment.mergeLfsSegments(
      fileLens,
      readFns,
      deletedBitsets,
    )
    return { bytes, docCount: liveTotal }
  }

  /**
   * Replace all currently open immutable segments with a single newly compacted
   * segment (or empty list if all docs were deleted).
   */
  swapMergedSegment(spec) {
    this._closeSegments()
    if (spec && spec.filePath) {
      this._segments.push(this._openSegmentEntry(spec))
    }
    return this._totalsSummary()
  }

  clear() {
    this._mem.clear()
    this._closeSegments()
  }

  stats() {
    const memStats = this._mem.stats()
    let segLive = 0
    let segDocs = 0
    let segDeleted = 0
    let segTerms = 0
    let segResidentBytes = 0
    for (const seg of this._segments) {
      const st = seg.reader.stats()
      segDocs += seg.docCount
      segDeleted += seg.deletedCount
      segLive += seg.docCount - seg.deletedCount
      segTerms += st.termCount
      segResidentBytes += st.residentBytes
    }
    return {
      count: memStats.count + segLive,
      docCount: memStats.docCount + segDocs,
      deleted: memStats.deleted + segDeleted,
      memDocs: memStats.count,
      termCount: memStats.termCount + segTerms,
      segmentCount: this._segments.length,
      memoryBytes: memStats.memoryBytes + segResidentBytes,
    }
  }

  close() {
    this._closeSegments()
    if (this._mem) {
      try {
        this._mem.free()
      } catch {}
      this._mem = null
    }
  }
}

module.exports = {
  FtNamespaceRuntime,
  popcountBytes,
  makeFdReader,
}
