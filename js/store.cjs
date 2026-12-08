'use strict'

const crypto = require('node:crypto')
const fs = require('node:fs/promises')
const path = require('node:path')

const { crc32Hex } = require('./crc32.cjs')
const { LunaWorkerHost } = require('./worker.cjs')

const ENVELOPE_VERSION = 1
const VALID_METRICS = new Set(['cosine', 'euclidean', 'dot'])
const PACK_CHUNK_SIZE = 1024

let tempSeq = 0

function yieldEventLoop() {
  return new Promise((resolve) => setImmediate(resolve))
}

function getBinding(scalar) {
  return scalar
    ? require(path.join(__dirname, '..', 'pkg', 'nodejs-scalar', 'luna_vdb.js'))
    : require(path.join(__dirname, '..', 'pkg', 'nodejs', 'luna_vdb.js'))
}

function normalizeMetric(metric) {
  if (typeof metric !== 'string') {
    throw new TypeError(`invalid metric: expected "cosine", "euclidean", or "dot"`)
  }
  const lower = metric.toLowerCase()
  if (lower === 'l2') return 'euclidean'
  if (lower === 'dotproduct' || lower === 'ip' || lower === 'inner_product') return 'dot'
  if (!VALID_METRICS.has(lower)) {
    throw new Error(`unknown distance ${JSON.stringify(metric)}; expected "cosine", "euclidean", or "dot"`)
  }
  return lower
}

function namespaceToFileId(namespace) {
  return crypto.createHash('sha256').update(namespace, 'utf8').digest('hex')
}

function encodeEnvelope(data) {
  const body = JSON.stringify(data)
  const crc32 = crc32Hex(Buffer.from(body, 'utf8'))
  return Buffer.from(JSON.stringify({ version: ENVELOPE_VERSION, crc32, body }), 'utf8')
}

function decodeEnvelope(bytes, label) {
  let outer
  try {
    outer = JSON.parse(bytes.toString('utf8'))
  } catch (error) {
    throw new Error(`corrupt luna-store ${label}: invalid JSON (${error.message})`)
  }
  if (!outer || typeof outer !== 'object') {
    throw new Error(`corrupt luna-store ${label}: invalid envelope`)
  }
  if (outer.version !== ENVELOPE_VERSION) {
    throw new Error(`corrupt luna-store ${label}: unsupported format version ${outer.version}`)
  }
  if (typeof outer.crc32 !== 'string' || typeof outer.body !== 'string') {
    throw new Error(`corrupt luna-store ${label}: missing checksum or body`)
  }
  const actual = crc32Hex(Buffer.from(outer.body, 'utf8'))
  if (actual !== outer.crc32) {
    throw new Error(
      `corrupt luna-store ${label}: checksum mismatch (expected ${outer.crc32}, got ${actual})`,
    )
  }
  try {
    return JSON.parse(outer.body)
  } catch (error) {
    throw new Error(`corrupt luna-store ${label}: invalid payload JSON (${error.message})`)
  }
}

async function atomicWriteFile(targetPath, data) {
  const dir = path.dirname(targetPath)
  await fs.mkdir(dir, { recursive: true })
  tempSeq += 1
  const rand = crypto.randomBytes(6).toString('hex')
  const tmpPath = `${targetPath}.tmp.${process.pid}.${tempSeq}.${rand}`
  let fh = null
  try {
    fh = await fs.open(tmpPath, 'w')
    await fh.writeFile(data)
    await fh.sync()
    await fh.close()
    fh = null
    await fs.rename(tmpPath, targetPath)
  } catch (error) {
    if (fh) {
      try {
        await fh.close()
      } catch {}
    }
    try {
      await fs.unlink(tmpPath)
    } catch {}
    throw error
  }
}

async function unlinkIfExists(filePath) {
  try {
    await fs.unlink(filePath)
  } catch (error) {
    if (error && error.code !== 'ENOENT') {
      throw error
    }
  }
}

function validateEmbeddingVector(embedding, label) {
  const isTyped = embedding instanceof Float32Array
  const isArray = Array.isArray(embedding)
  if (!isTyped && !isArray) {
    throw new TypeError(`${label} must be a number[] or Float32Array`)
  }
  if (embedding.length === 0) {
    throw new Error(`${label} is empty`)
  }
  for (let i = 0; i < embedding.length; i += 1) {
    const v = embedding[i]
    if (typeof v !== 'number' || !Number.isFinite(v)) {
      throw new Error(`${label} has a non-finite value (NaN or infinity) at index ${i}`)
    }
  }
  return embedding
}

function cloneJsonPayload(payload, id) {
  if (payload === undefined) {
    return { hasPayload: false, value: undefined }
  }
  let serialized
  try {
    serialized = JSON.stringify(payload)
  } catch (error) {
    throw new TypeError(`payload for id ${JSON.stringify(id)} is not JSON-serializable: ${error.message}`)
  }
  if (serialized === undefined) {
    throw new TypeError(`payload for id ${JSON.stringify(id)} is not JSON-serializable`)
  }
  return { hasPayload: true, value: JSON.parse(serialized) }
}

/**
 * Persistent multi-namespace vector + JSON payload store backed by LunaVDB.
 */
class LunaStore {
  /**
   * @param {object} options
   */
  constructor(options) {
    if (!options || typeof options !== 'object' || typeof options.dir !== 'string' || options.dir.length === 0) {
      throw new TypeError('LunaStore requires a non-empty `dir` string option')
    }

    this._dir = path.resolve(options.dir)
    this._namespacesDir = path.join(this._dir, 'namespaces')
    this._catalogPath = path.join(this._dir, 'catalog.json')

    this._explicitMetric = options.metric !== undefined ? normalizeMetric(options.metric) : null
    this._metric = this._explicitMetric || 'cosine'
    this._exact = Boolean(options.exact)
    this._useWorker = options.worker !== undefined ? Boolean(options.worker) : true
    this._scalar = Boolean(options.scalar)
    this._indexOptions = options.indexOptions && typeof options.indexOptions === 'object'
      ? { ...options.indexOptions }
      : {}
    delete this._indexOptions.distance

    this._initialized = false
    this._disposing = false
    this._disposed = false
    this._queue = Promise.resolve()

    /** @type {{ version: number, metric: string, namespaces: Record<string, { fileId: string, metric: string, dimension: number, count: number, updatedAt: number }> }} */
    this._catalog = {
      version: ENVELOPE_VERSION,
      metric: this._metric,
      namespaces: Object.create(null),
    }

    /**
     * Hydrated namespace runtimes.
     * In worker mode: `{ handleId: number, payloads: Map<string, unknown> }`.
     * In local mode:  `{ db: LunaVDB, payloads: Map<string, unknown> }`.
     * @type {Map<string, { handleId?: number, db?: any, payloads: Map<string, unknown> }>}
     */
    this._loaded = new Map()

    this._host = this._useWorker
      ? new LunaWorkerHost({
          scalar: this._scalar,
          idleTimeoutMs: options.idleTimeoutMs,
          callTimeoutMs: options.callTimeoutMs,
          onRecycle: () => {
            // Everything committed is already persisted on disk; dropping hydrated
            // handles lets the Worker terminate and release Wasm linear memory.
            this._loaded.clear()
          },
        })
      : null
  }

  get dir() {
    return this._dir
  }

  get metric() {
    return this._metric
  }

  get isWorkerActive() {
    return this._host ? this._host.isActive : false
  }

  get isDisposed() {
    return this._disposed
  }

  _assertOpen() {
    if (this._disposing || this._disposed) {
      throw new Error('LunaStore has been disposed')
    }
  }

  _enqueue(fn) {
    if (this._disposing || this._disposed) {
      return Promise.reject(new Error('LunaStore has been disposed'))
    }
    const run = this._queue.then(() => {
      this._assertOpen()
      return fn()
    })
    this._queue = run.catch(() => {})
    return run
  }

  _snapshotPath(fileId) {
    return path.join(this._namespacesDir, `${fileId}.lvdb`)
  }

  _payloadsPath(fileId) {
    return path.join(this._namespacesDir, `${fileId}.payloads.json`)
  }

  _engineOptions(metric) {
    return {
      ...this._indexOptions,
      distance: metric,
      approximate: !this._exact,
    }
  }

  async _ensureInitialized() {
    if (this._initialized) return

    let bytes = null
    try {
      bytes = await fs.readFile(this._catalogPath)
    } catch (error) {
      if (!error || error.code !== 'ENOENT') {
        throw error
      }
    }

    if (bytes !== null) {
      const parsed = decodeEnvelope(bytes, 'catalog')
      if (!parsed || typeof parsed !== 'object' || typeof parsed.metric !== 'string' || !parsed.namespaces || typeof parsed.namespaces !== 'object') {
        throw new Error('corrupt luna-store catalog: missing required fields')
      }
      const diskMetric = normalizeMetric(parsed.metric)
      if (this._explicitMetric !== null && this._explicitMetric !== diskMetric) {
        throw new Error(
          `metric mismatch: store on disk uses ${JSON.stringify(diskMetric)}, requested ${JSON.stringify(this._explicitMetric)}`,
        )
      }
      this._metric = diskMetric

      const cleanNamespaces = Object.create(null)
      for (const [ns, meta] of Object.entries(parsed.namespaces)) {
        if (
          !meta ||
          typeof meta !== 'object' ||
          typeof meta.fileId !== 'string' ||
          typeof meta.metric !== 'string' ||
          typeof meta.dimension !== 'number' ||
          typeof meta.count !== 'number'
        ) {
          throw new Error(`corrupt luna-store catalog: invalid entry for namespace ${JSON.stringify(ns)}`)
        }
        cleanNamespaces[ns] = {
          fileId: meta.fileId,
          metric: normalizeMetric(meta.metric),
          dimension: meta.dimension,
          count: meta.count,
          updatedAt: typeof meta.updatedAt === 'number' ? meta.updatedAt : 0,
        }
      }

      this._catalog = {
        version: ENVELOPE_VERSION,
        metric: diskMetric,
        namespaces: cleanNamespaces,
      }
    }

    this._initialized = true
  }

  async _writeCatalog() {
    const plainNamespaces = {}
    for (const key of Object.keys(this._catalog.namespaces)) {
      plainNamespaces[key] = this._catalog.namespaces[key]
    }
    const payload = encodeEnvelope({
      version: ENVELOPE_VERSION,
      metric: this._catalog.metric,
      namespaces: plainNamespaces,
    })
    await atomicWriteFile(this._catalogPath, payload)
  }

  async _ensureNamespaceLoaded(namespace, createIfMissing) {
    const existing = this._loaded.get(namespace)
    if (existing) {
      // If the worker was recycled externally or crashed, reload from disk.
      if (!this._useWorker || this._host.isActive) {
        return existing
      }
      this._loaded.delete(namespace)
    }

    const meta = this._catalog.namespaces[namespace]
    if (!meta) {
      if (!createIfMissing) {
        return null
      }
      const options = this._engineOptions(this._metric)
      if (this._useWorker) {
        const handleId = this._host.allocHandleId()
        await this._host.call('create', handleId, { options })
        const runtime = { handleId, payloads: new Map() }
        this._loaded.set(namespace, runtime)
        return runtime
      }
      const { LunaVDB } = getBinding(this._scalar)
      const runtime = { db: new LunaVDB(options), payloads: new Map() }
      this._loaded.set(namespace, runtime)
      return runtime
    }

    // Hydrate from disk with full integrity & metadata validation.
    const [snapshotBytes, payloadBytes] = await Promise.all([
      fs.readFile(this._snapshotPath(meta.fileId)),
      fs.readFile(this._payloadsPath(meta.fileId)),
    ])

    const decodedPayloads = decodeEnvelope(payloadBytes, `payloads for ${JSON.stringify(namespace)}`)
    if (!decodedPayloads || typeof decodedPayloads !== 'object' || Array.isArray(decodedPayloads)) {
      throw new Error(`corrupt luna-store payloads for ${JSON.stringify(namespace)}: expected object map`)
    }
    const payloads = new Map()
    for (const [id, value] of Object.entries(decodedPayloads)) {
      payloads.set(id, value)
    }

    const loadOptions = this._engineOptions(meta.metric)
    let loadedMeta
    if (this._useWorker) {
      const handleId = this._host.allocHandleId()
      const transferBuf = new Uint8Array(snapshotBytes.byteLength)
      transferBuf.set(snapshotBytes)
      loadedMeta = await this._host.call(
        'deserialize',
        handleId,
        { bytes: transferBuf, options: loadOptions },
        [transferBuf.buffer],
      )
      if (loadedMeta.distance !== meta.metric) {
        await this._host.call('free', handleId).catch(() => {})
        throw new Error(
          `corrupt luna-store snapshot for ${JSON.stringify(namespace)}: metric mismatch (catalog ${meta.metric}, snapshot ${loadedMeta.distance})`,
        )
      }
      if (loadedMeta.dimension !== meta.dimension || loadedMeta.size !== meta.count) {
        await this._host.call('free', handleId).catch(() => {})
        throw new Error(
          `corrupt luna-store snapshot for ${JSON.stringify(namespace)}: metadata mismatch (catalog dim=${meta.dimension} count=${meta.count}, snapshot dim=${loadedMeta.dimension} count=${loadedMeta.size})`,
        )
      }
      const runtime = { handleId, payloads }
      this._loaded.set(namespace, runtime)
      return runtime
    }

    const { LunaVDB } = getBinding(this._scalar)
    const db = LunaVDB.deserialize(snapshotBytes, loadOptions)
    if (db.distance() !== meta.metric || db.dimension() !== meta.dimension || db.size() !== meta.count) {
      const gotMetric = db.distance()
      const gotDim = db.dimension()
      const gotSize = db.size()
      db.free()
      throw new Error(
        `corrupt luna-store snapshot for ${JSON.stringify(namespace)}: metadata mismatch (catalog metric=${meta.metric} dim=${meta.dimension} count=${meta.count}, snapshot metric=${gotMetric} dim=${gotDim} count=${gotSize})`,
      )
    }
    const runtime = { db, payloads }
    this._loaded.set(namespace, runtime)
    return runtime
  }

  async _dropLoaded(namespace) {
    const runtime = this._loaded.get(namespace)
    if (!runtime) return
    this._loaded.delete(namespace)
    if (this._useWorker) {
      if (this._host.isActive) {
        await this._host.call('free', runtime.handleId).catch(() => {})
      }
    } else if (runtime.db) {
      runtime.db.free()
    }
  }

  async _persistNamespace(namespace, runtime, metric, dimension, count) {
    const existingMeta = this._catalog.namespaces[namespace]
    const fileId = existingMeta ? existingMeta.fileId : namespaceToFileId(namespace)

    const snapshotBytes = this._useWorker
      ? await this._host.call('serialize', runtime.handleId, { compressed: true })
      : runtime.db.serialize(true)

    const payloadObj = Object.create(null)
    for (const [id, value] of runtime.payloads.entries()) {
      payloadObj[id] = value
    }
    const payloadBytes = encodeEnvelope(payloadObj)

    await atomicWriteFile(this._snapshotPath(fileId), snapshotBytes)
    await atomicWriteFile(this._payloadsPath(fileId), payloadBytes)

    this._catalog.namespaces[namespace] = {
      fileId,
      metric,
      dimension,
      count,
      updatedAt: Date.now(),
    }
    await this._writeCatalog()
  }

  /**
   * Upsert a batch of vectors and optional JSON payloads into a namespace.
   * All-or-nothing: any invalid item rejects the entire batch with zero partial writes.
   */
  upsert(namespace, items) {
    return this._enqueue(async () => {
      if (typeof namespace !== 'string') {
        throw new TypeError('namespace must be a string')
      }
      if (!Array.isArray(items)) {
        throw new TypeError('items must be an array')
      }

      await this._ensureInitialized()
      if (items.length === 0) {
        return
      }

      const existingMeta = this._catalog.namespaces[namespace]
      let expectedDim = existingMeta && existingMeta.count > 0 ? existingMeta.dimension : 0

      // Phase 1: Validate the entire batch and prepare packed Float32Array + cloned payloads
      // BEFORE mutating any engine or disk state.
      const count = items.length
      const ids = new Array(count)
      const clonedPayloads = new Array(count)
      let packed = null

      for (let i = 0; i < count; i += 1) {
        if (i > 0 && i % PACK_CHUNK_SIZE === 0) {
          await yieldEventLoop()
        }
        const item = items[i]
        if (!item || typeof item !== 'object') {
          throw new TypeError(`item at index ${i} must be an object`)
        }
        if (typeof item.id !== 'string') {
          throw new TypeError(`item at index ${i} must have a string id`)
        }
        const emb = validateEmbeddingVector(
          item.embedding,
          `embedding for id ${JSON.stringify(item.id)}`,
        )
        if (expectedDim === 0) {
          expectedDim = emb.length
          packed = new Float32Array(count * expectedDim)
        } else if (emb.length !== expectedDim) {
          throw new Error(`dimension mismatch: index expects ${expectedDim}, got ${emb.length}`)
        }
        if (packed === null) {
          packed = new Float32Array(count * expectedDim)
        }

        const cloned = cloneJsonPayload(item.payload, item.id)
        ids[i] = item.id
        clonedPayloads[i] = cloned

        const base = i * expectedDim
        if (emb instanceof Float32Array) {
          packed.set(emb, base)
        } else {
          for (let j = 0; j < expectedDim; j += 1) {
            packed[base + j] = emb[j]
          }
        }
      }

      // Phase 2: Hydrate or create engine handle and apply batch.
      const runtime = await this._ensureNamespaceLoaded(namespace, true)
      const metric = existingMeta ? existingMeta.metric : this._metric

      let newSize
      let newDim
      if (this._useWorker) {
        const res = await this._host.call(
          'upsertFlat',
          runtime.handleId,
          { ids, data: packed, dim: expectedDim },
          [packed.buffer],
        )
        newSize = res.size
        newDim = res.dimension
      } else {
        runtime.db.upsertFlat(ids, packed, expectedDim)
        newSize = runtime.db.size()
        newDim = runtime.db.dimension()
      }

      // Phase 3: Apply payloads (last-write-wins matching engine semantics) & persist atomically.
      for (let i = 0; i < count; i += 1) {
        const entry = clonedPayloads[i]
        if (entry.hasPayload) {
          runtime.payloads.set(ids[i], entry.value)
        } else {
          runtime.payloads.delete(ids[i])
        }
      }

      try {
        await this._persistNamespace(namespace, runtime, metric, newDim, newSize)
      } catch (error) {
        // Drop mutated in-memory state so subsequent operations reload last committed disk state.
        await this._dropLoaded(namespace)
        throw error
      }
    })
  }

  /**
   * Search a namespace for nearest neighbors.
   */
  search(namespace, embedding, options = {}) {
    return this._enqueue(async () => {
      if (typeof namespace !== 'string') {
        throw new TypeError('namespace must be a string')
      }
      const query = validateEmbeddingVector(embedding, 'query vector')

      const topK = options && options.topK !== undefined ? options.topK : 10
      const offset = options && options.offset !== undefined ? options.offset : 0
      const exactOverride = options && options.exact !== undefined ? Boolean(options.exact) : this._exact
      const filter = options && options.filter !== undefined ? options.filter : null

      if (!Number.isInteger(topK) || topK < 0) {
        throw new TypeError('topK must be a non-negative integer')
      }
      if (!Number.isInteger(offset) || offset < 0) {
        throw new TypeError('offset must be a non-negative integer')
      }
      if (filter !== null && typeof filter !== 'function') {
        throw new TypeError('filter must be a function')
      }

      await this._ensureInitialized()
      const meta = this._catalog.namespaces[namespace]
      if (!meta || meta.count === 0) {
        return []
      }

      if (query.length !== meta.dimension) {
        throw new Error(`dimension mismatch: index expects ${meta.dimension}, got ${query.length}`)
      }

      if (topK === 0) {
        return []
      }

      const runtime = await this._ensureNamespaceLoaded(namespace, false)
      if (!runtime) {
        return []
      }

      const total = meta.count
      const needed = offset + topK
      const queryTyped = query instanceof Float32Array ? query : Float32Array.from(query)

      const runSearch = async (k, useExact) => {
        if (this._useWorker) {
          const copy = queryTyped.slice()
          const op = useExact ? 'searchExact' : 'search'
          return this._host.call(op, runtime.handleId, { query: copy, k }, [copy.buffer])
        }
        return useExact ? runtime.db.searchExact(queryTyped, k) : runtime.db.search(queryTyped, k)
      }

      const toHit = (neighbor) => {
        if (runtime.payloads.has(neighbor.id)) {
          return {
            id: neighbor.id,
            score: neighbor.distance,
            payload: runtime.payloads.get(neighbor.id),
          }
        }
        return {
          id: neighbor.id,
          score: neighbor.distance,
        }
      }

      if (!filter) {
        const res = await runSearch(Math.min(needed, total), exactOverride)
        return res.neighbors.slice(offset, needed).map(toHit)
      }

      // Adaptive overfetch with exact fallback for high-selectivity filters.
      let fetchK = Math.min(total, Math.max(needed * 4, 32))
      let useExact = exactOverride || fetchK >= Math.ceil(total / 2)

      while (true) {
        const res = await runSearch(fetchK, useExact)
        const matched = []
        for (let i = 0; i < res.neighbors.length; i += 1) {
          const neighbor = res.neighbors[i]
          const payload = runtime.payloads.get(neighbor.id)
          if (filter(payload, neighbor.id)) {
            matched.push(neighbor)
            if (matched.length >= needed) {
              break
            }
          }
        }

        if (matched.length >= needed) {
          return matched.slice(offset, needed).map(toHit)
        }

        if (fetchK >= total) {
          if (!res.exact) {
            // Final exact full scan guarantees 100% recall on high-selectivity filters.
            const exactRes = await runSearch(total, true)
            const exactMatched = []
            for (let i = 0; i < exactRes.neighbors.length; i += 1) {
              const neighbor = exactRes.neighbors[i]
              const payload = runtime.payloads.get(neighbor.id)
              if (filter(payload, neighbor.id)) {
                exactMatched.push(neighbor)
                if (exactMatched.length >= needed) {
                  break
                }
              }
            }
            return exactMatched.slice(offset, needed).map(toHit)
          }
          return matched.slice(offset, needed).map(toHit)
        }

        fetchK = Math.min(total, fetchK * 4)
        if (fetchK >= Math.ceil(total / 2)) {
          useExact = true
        }
      }
    })
  }

  /**
   * Remove IDs from a namespace idempotently (missing namespace or missing IDs are ignored).
   */
  remove(namespace, ids) {
    return this._enqueue(async () => {
      if (typeof namespace !== 'string') {
        throw new TypeError('namespace must be a string')
      }
      if (!Array.isArray(ids)) {
        throw new TypeError('ids must be an array')
      }
      for (let i = 0; i < ids.length; i += 1) {
        if (typeof ids[i] !== 'string') {
          throw new TypeError(`id at index ${i} must be a string`)
        }
      }

      await this._ensureInitialized()
      const meta = this._catalog.namespaces[namespace]
      if (!meta || ids.length === 0) {
        return
      }

      const runtime = await this._ensureNamespaceLoaded(namespace, false)
      if (!runtime) {
        return
      }

      const prevCount = meta.count
      let newSize
      let newDim
      if (this._useWorker) {
        const res = await this._host.call('remove', runtime.handleId, { ids })
        newSize = res.size
        newDim = res.dimension
      } else {
        runtime.db.remove(ids)
        newSize = runtime.db.size()
        newDim = runtime.db.dimension()
      }

      if (newSize === prevCount) {
        return
      }

      for (let i = 0; i < ids.length; i += 1) {
        runtime.payloads.delete(ids[i])
      }

      if (newSize === 0) {
        const fileId = meta.fileId
        delete this._catalog.namespaces[namespace]
        await this._writeCatalog()
        await this._dropLoaded(namespace)
        await Promise.all([
          unlinkIfExists(this._snapshotPath(fileId)),
          unlinkIfExists(this._payloadsPath(fileId)),
        ])
        return
      }

      try {
        await this._persistNamespace(namespace, runtime, meta.metric, newDim, newSize)
      } catch (error) {
        await this._dropLoaded(namespace)
        throw error
      }
    })
  }

  /**
   * Clear and remove a namespace (idempotent if it does not exist).
   */
  clear(namespace) {
    return this._enqueue(async () => {
      if (typeof namespace !== 'string') {
        throw new TypeError('namespace must be a string')
      }
      await this._ensureInitialized()
      const meta = this._catalog.namespaces[namespace]
      if (!meta) {
        await this._dropLoaded(namespace)
        return
      }

      const fileId = meta.fileId
      delete this._catalog.namespaces[namespace]
      await this._writeCatalog()
      await this._dropLoaded(namespace)
      await Promise.all([
        unlinkIfExists(this._snapshotPath(fileId)),
        unlinkIfExists(this._payloadsPath(fileId)),
      ])
    })
  }

  /**
   * Number of vectors stored in `namespace` (0 if missing).
   */
  count(namespace) {
    return this._enqueue(async () => {
      if (typeof namespace !== 'string') {
        throw new TypeError('namespace must be a string')
      }
      await this._ensureInitialized()
      const meta = this._catalog.namespaces[namespace]
      return meta ? meta.count : 0
    })
  }

  /**
   * List all existing namespace names (exact lossless original strings).
   */
  namespaces() {
    return this._enqueue(async () => {
      await this._ensureInitialized()
      return Object.keys(this._catalog.namespaces)
    })
  }

  /**
   * Alias of `namespaces()`.
   */
  listNamespaces() {
    return this.namespaces()
  }

  async dispose() {
    if (this._disposed) return
    this._disposing = true
    // Wait for any already-queued operation to finish cleanly before tearing down.
    try {
      await this._queue
    } catch {}
    this._disposed = true

    if (!this._useWorker) {
      for (const runtime of this._loaded.values()) {
        if (runtime.db) {
          runtime.db.free()
        }
      }
    }
    this._loaded.clear()

    if (this._host) {
      await this._host.dispose()
    }
  }

  async close() {
    await this.dispose()
  }

  async [Symbol.asyncDispose]() {
    await this.dispose()
  }
}

function createLunaStore(options) {
  return new LunaStore(options)
}

module.exports = {
  LunaStore,
  createLunaStore,
}
