'use strict'

const crypto = require('node:crypto')
const fs = require('node:fs/promises')
const path = require('node:path')

const { crc32, crc32Hex } = require('./crc32.cjs')
const { LunaWorkerHost } = require('./worker.cjs')
const { FtNamespaceRuntime } = require('./fulltext-runtime.cjs')

const ENVELOPE_VERSION = 1
const VALID_METRICS = new Set(['cosine', 'euclidean', 'dot'])
const VALID_MODES = new Set(['vector', 'fulltext', 'hybrid'])
const PACK_CHUNK_SIZE = 1024
const WAL_MAGIC_0 = 0x4c // 'L'
const WAL_MAGIC_1 = 0x57 // 'W'
const WAL_HEADER_BYTES = 10
const DEFAULT_FLUSH_THRESHOLD = 2000
const DEFAULT_MERGE_SEGMENTS = 6
const DEFAULT_TOMBSTONE_RATIO = 0.3
const DEFAULT_CACHE_BYTES = 2 * 1024 * 1024

let tempSeq = 0

function yieldEventLoop() {
  return new Promise((resolve) => setImmediate(resolve))
}

function getBinding(scalar) {
  return scalar
    ? require(path.join(__dirname, 'nodejs-scalar', 'luna_vdb.js'))
    : require(path.join(__dirname, 'nodejs', 'luna_vdb.js'))
}

function sniffSnapshotVersion(bytes) {
  if (!bytes || bytes.length < 6) return 0
  // LVD2 or LVD3
  if (bytes[0] === 0x4c && bytes[1] === 0x56 && bytes[2] === 0x44 && (bytes[3] === 0x32 || bytes[3] === 0x33)) {
    return bytes[4] | (bytes[5] << 8)
  }
  // Gzip magic 0x1f 0x8b
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
    return 1
  }
  return 0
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

async function statSizeIfExists(filePath) {
  try {
    const st = await fs.stat(filePath)
    return st.size
  } catch (error) {
    if (error && error.code === 'ENOENT') {
      return 0
    }
    throw error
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
    return undefined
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
  return JSON.parse(serialized)
}

function normalizeMode(mode) {
  if (mode === undefined) return 'vector'
  if (typeof mode !== 'string') {
    throw new TypeError('invalid mode: expected "vector", "fulltext", or "hybrid"')
  }
  const lower = mode.toLowerCase()
  if (!VALID_MODES.has(lower)) {
    throw new TypeError(`unknown mode ${JSON.stringify(mode)}; expected "vector", "fulltext", or "hybrid"`)
  }
  return lower
}

function encodeWalFrame(record) {
  const payload = Buffer.from(JSON.stringify(record), 'utf8')
  const frame = Buffer.allocUnsafe(WAL_HEADER_BYTES + payload.length)
  frame[0] = WAL_MAGIC_0
  frame[1] = WAL_MAGIC_1
  frame.writeUInt32LE(payload.length, 2)
  frame.writeUInt32LE(crc32(payload), 6)
  payload.copy(frame, WAL_HEADER_BYTES)
  return frame
}

async function readWalFrames(walPath) {
  let buf
  try {
    buf = await fs.readFile(walPath)
  } catch (error) {
    if (error && error.code === 'ENOENT') {
      return { ops: [], validBytes: 0, totalBytes: 0 }
    }
    throw error
  }
  const ops = []
  let pos = 0
  while (pos + WAL_HEADER_BYTES <= buf.length) {
    if (buf[pos] !== WAL_MAGIC_0 || buf[pos + 1] !== WAL_MAGIC_1) {
      break
    }
    const len = buf.readUInt32LE(pos + 2)
    const expectedCrc = buf.readUInt32LE(pos + 6)
    const end = pos + WAL_HEADER_BYTES + len
    if (end > buf.length) {
      // Truncated tail frame (crash mid-write) — stop cleanly!
      break
    }
    const payload = buf.subarray(pos + WAL_HEADER_BYTES, end)
    if (crc32(payload) !== expectedCrc) {
      // Corrupt tail frame — stop cleanly!
      break
    }
    try {
      ops.push(JSON.parse(payload.toString('utf8')))
    } catch {
      break
    }
    pos = end
  }
  return { ops, validBytes: pos, totalBytes: buf.length }
}

function formatSegName(segId) {
  const num = String(segId).padStart(6, '0')
  return {
    file: `seg_${num}.lfs`,
    delFile: `seg_${num}.del`,
  }
}

function validateFulltextItems(items) {
  if (!Array.isArray(items)) {
    throw new TypeError('items must be an array')
  }
  const normalized = new Array(items.length)
  for (let i = 0; i < items.length; i += 1) {
    const item = items[i]
    if (!item || typeof item !== 'object') {
      throw new TypeError(`fulltext item at index ${i} must be an object`)
    }
    if (typeof item.id !== 'string') {
      throw new TypeError(`fulltext item at index ${i} must have a string id`)
    }
    const entry = { id: item.id }
    if (item.tokens !== undefined && item.tokens !== null) {
      if (typeof item.tokens !== 'object' || Array.isArray(item.tokens)) {
        throw new TypeError(`fulltext item at index ${i}: tokens must be an object`)
      }
      const cleanTokens = {}
      for (const [fname, toks] of Object.entries(item.tokens)) {
        if (!Array.isArray(toks)) {
          throw new TypeError(`fulltext item at index ${i}: tokens[${JSON.stringify(fname)}] must be an array`)
        }
        for (let j = 0; j < toks.length; j += 1) {
          if (typeof toks[j] !== 'string') {
            throw new TypeError(`fulltext item at index ${i}: tokens[${JSON.stringify(fname)}][${j}] must be a string`)
          }
        }
        cleanTokens[fname] = toks.slice()
      }
      entry.tokens = cleanTokens
    } else if (item.fields !== undefined && item.fields !== null) {
      if (typeof item.fields !== 'object' || Array.isArray(item.fields)) {
        throw new TypeError(`fulltext item at index ${i}: fields must be an object`)
      }
      const cleanFields = {}
      for (const [fname, val] of Object.entries(item.fields)) {
        if (val === undefined || val === null) continue
        if (typeof val !== 'string') {
          throw new TypeError(`fulltext item at index ${i}: fields[${JSON.stringify(fname)}] must be a string`)
        }
        cleanFields[fname] = val
      }
      entry.fields = cleanFields
    } else if (typeof item.text === 'string') {
      entry.fields = { content: item.text }
    } else {
      entry.fields = {}
    }

    if (item.payload !== undefined) {
      entry.payload = cloneJsonPayload(item.payload, item.id)
    }
    normalized[i] = entry
  }
  return normalized
}

function neighborToHit(neighbor) {
  if ('payload' in neighbor && neighbor.payload !== undefined) {
    return {
      id: neighbor.id,
      score: neighbor.distance,
      payload: neighbor.payload,
    }
  }
  return {
    id: neighbor.id,
    score: neighbor.distance,
  }
}

/**
 * Persistent multi-namespace vector + embedded metadata payload store backed by LunaVDB.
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

    this._mode = normalizeMode(options.mode)
    this._name = typeof options.name === 'string' && options.name.length > 0 ? options.name : 'luna-vdb'
    this._explicitMetric = options.metric !== undefined ? normalizeMetric(options.metric) : null
    this._metric = this._explicitMetric || 'cosine'
    this._exact = Boolean(options.exact)
    this._useWorker = options.worker !== undefined ? Boolean(options.worker) : true
    this._scalar = Boolean(options.scalar)
    this._cjkUnigrams = Boolean(options.cjkUnigrams)
    this._flushThreshold = typeof options.flushThreshold === 'number' && options.flushThreshold > 0
      ? Math.floor(options.flushThreshold)
      : DEFAULT_FLUSH_THRESHOLD
    this._mergeSegmentThreshold = typeof options.mergeSegmentThreshold === 'number' && options.mergeSegmentThreshold > 0
      ? Math.floor(options.mergeSegmentThreshold)
      : DEFAULT_MERGE_SEGMENTS
    this._tombstoneRatioThreshold = typeof options.tombstoneRatioThreshold === 'number' && options.tombstoneRatioThreshold > 0 && options.tombstoneRatioThreshold <= 1
      ? options.tombstoneRatioThreshold
      : DEFAULT_TOMBSTONE_RATIO
    this._cacheBytes = typeof options.cacheBytes === 'number' && options.cacheBytes > 0
      ? Math.floor(options.cacheBytes)
      : DEFAULT_CACHE_BYTES
    this._indexOptions = options.indexOptions && typeof options.indexOptions === 'object'
      ? { ...options.indexOptions }
      : {}
    if (options.quantization !== undefined && this._indexOptions.quantization === undefined) {
      this._indexOptions.quantization = options.quantization
    }
    delete this._indexOptions.distance

    this._initialized = false
    this._disposing = false
    this._disposed = false
    this._queue = Promise.resolve()

    this._catalog = {
      version: ENVELOPE_VERSION,
      metric: this._metric,
      namespaces: Object.create(null),
      fulltextNamespaces: Object.create(null),
    }

    /**
     * Hydrated vector namespace runtimes.
     * @type {Map<string, { handleId?: number, db?: any }>}
     */
    this._loaded = new Map()

    /**
     * Hydrated fulltext namespace runtimes.
     * In worker mode: `{ handleId: number, manifest: object }`.
     * In local mode:  `{ rt: FtNamespaceRuntime, manifest: object }`.
     * @type {Map<string, { handleId?: number, rt?: FtNamespaceRuntime, manifest: any }>}
     */
    this._ftLoaded = new Map()

    this._host = this._useWorker
      ? new LunaWorkerHost({
          scalar: this._scalar,
          idleTimeoutMs: options.idleTimeoutMs,
          callTimeoutMs: options.callTimeoutMs,
          onRecycle: () => {
            // Everything committed is already persisted on disk (snapshot / WAL + segments);
            // dropping hydrated handles lets the Worker terminate and release Wasm memory.
            this._loaded.clear()
            this._ftLoaded.clear()
          },
        })
      : null
  }

  get dir() {
    return this._dir
  }

  get name() {
    return this._name
  }

  get mode() {
    return this._mode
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

  _ftNamespaceDir(fileId) {
    return path.join(this._namespacesDir, fileId)
  }

  _ftManifestPath(fileId) {
    return path.join(this._namespacesDir, fileId, 'manifest.json')
  }

  _ftWalPath(fileId) {
    return path.join(this._namespacesDir, fileId, 'wal.log')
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
          exact: typeof meta.exact === 'boolean' ? meta.exact : undefined,
          indexed: typeof meta.indexed === 'boolean' ? meta.indexed : undefined,
          quantization: typeof meta.quantization === 'string' ? meta.quantization : undefined,
          diskBytes: typeof meta.diskBytes === 'number' ? meta.diskBytes : undefined,
          embeddedPayloads: Boolean(meta.embeddedPayloads),
          updatedAt: typeof meta.updatedAt === 'number' ? meta.updatedAt : 0,
        }
      }

      const cleanFtNamespaces = Object.create(null)
      if (parsed.fulltextNamespaces && typeof parsed.fulltextNamespaces === 'object') {
        for (const [ns, meta] of Object.entries(parsed.fulltextNamespaces)) {
          if (!meta || typeof meta !== 'object' || typeof meta.fileId !== 'string') {
            continue
          }
          cleanFtNamespaces[ns] = {
            fileId: meta.fileId,
            count: typeof meta.count === 'number' ? meta.count : 0,
            deleted: typeof meta.deleted === 'number' ? meta.deleted : 0,
            segments: typeof meta.segments === 'number' ? meta.segments : 0,
            memDocs: typeof meta.memDocs === 'number' ? meta.memDocs : 0,
            diskBytes: typeof meta.diskBytes === 'number' ? meta.diskBytes : 0,
            updatedAt: typeof meta.updatedAt === 'number' ? meta.updatedAt : 0,
          }
        }
      }

      this._catalog = {
        version: ENVELOPE_VERSION,
        metric: diskMetric,
        namespaces: cleanNamespaces,
        fulltextNamespaces: cleanFtNamespaces,
      }
    }

    this._initialized = true
  }

  async _writeCatalog() {
    const plainNamespaces = {}
    for (const key of Object.keys(this._catalog.namespaces)) {
      plainNamespaces[key] = this._catalog.namespaces[key]
    }
    const plainFtNamespaces = {}
    const ftKeys = Object.keys(this._catalog.fulltextNamespaces)
    for (const key of ftKeys) {
      plainFtNamespaces[key] = this._catalog.fulltextNamespaces[key]
    }
    const body = {
      version: ENVELOPE_VERSION,
      metric: this._catalog.metric,
      namespaces: plainNamespaces,
    }
    if (ftKeys.length > 0) {
      body.fulltextNamespaces = plainFtNamespaces
    }
    const payload = encodeEnvelope(body)
    await atomicWriteFile(this._catalogPath, payload)
  }

  async _readLegacyPayloadsIfPresent(namespace, fileId) {
    let payloadBytes
    try {
      payloadBytes = await fs.readFile(this._payloadsPath(fileId))
    } catch (error) {
      if (error && error.code === 'ENOENT') {
        return null
      }
      throw error
    }

    const decodedPayloads = decodeEnvelope(payloadBytes, `payloads for ${JSON.stringify(namespace)}`)
    if (!decodedPayloads || typeof decodedPayloads !== 'object' || Array.isArray(decodedPayloads)) {
      throw new Error(`corrupt luna-store payloads for ${JSON.stringify(namespace)}: expected object map`)
    }
    const entries = Object.entries(decodedPayloads)
    if (entries.length === 0) {
      return null
    }
    const ids = new Array(entries.length)
    const values = new Array(entries.length)
    for (let i = 0; i < entries.length; i += 1) {
      ids[i] = entries[i][0]
      values[i] = entries[i][1]
    }
    return { ids, values }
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
        const runtime = { handleId }
        this._loaded.set(namespace, runtime)
        return runtime
      }
      const { LunaVDB } = getBinding(this._scalar)
      const runtime = { db: new LunaVDB(options) }
      this._loaded.set(namespace, runtime)
      return runtime
    }

    // Hydrate from disk with full integrity & metadata validation.
    const snapshotBytes = await fs.readFile(this._snapshotPath(meta.fileId))
    const snapVersion = sniffSnapshotVersion(snapshotBytes)
    const shouldCheckLegacyPayloads = !meta.embeddedPayloads && snapVersion < 3
    const legacyPayloads = shouldCheckLegacyPayloads
      ? await this._readLegacyPayloadsIfPresent(namespace, meta.fileId)
      : null

    const loadOptions = this._engineOptions(meta.metric)
    if (this._useWorker) {
      const handleId = this._host.allocHandleId()
      const transferBuf = new Uint8Array(snapshotBytes.byteLength)
      transferBuf.set(snapshotBytes)
      const loadedMeta = await this._host.call(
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
      if (legacyPayloads) {
        await this._host.call('setPayloads', handleId, {
          ids: legacyPayloads.ids,
          payloads: legacyPayloads.values,
        })
      }
      const runtime = { handleId }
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
    if (legacyPayloads) {
      db.setPayloads(legacyPayloads.ids, legacyPayloads.values)
    }
    const runtime = { db }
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

  async _persistNamespace(namespace, runtime, metric, dimension, count, liveStats) {
    const existingMeta = this._catalog.namespaces[namespace]
    const fileId = existingMeta ? existingMeta.fileId : namespaceToFileId(namespace)
    const hadLegacySidecar = Boolean(existingMeta && !existingMeta.embeddedPayloads)

    const snapshotBytes = this._useWorker
      ? await this._host.call('serialize', runtime.handleId, { compressed: true })
      : runtime.db.serialize(true)

    await atomicWriteFile(this._snapshotPath(fileId), snapshotBytes)

    this._catalog.namespaces[namespace] = {
      fileId,
      metric,
      dimension,
      count,
      exact: liveStats ? Boolean(liveStats.exact) : (this._exact || false),
      indexed: liveStats ? Boolean(liveStats.indexed) : false,
      quantization: liveStats && liveStats.quantization ? liveStats.quantization : 'none',
      diskBytes: snapshotBytes.byteLength,
      embeddedPayloads: true,
      updatedAt: Date.now(),
    }
    await this._writeCatalog()

    // Transparently clean up legacy `.payloads.json` once unified v3 `.lvdb` + catalog commit.
    if (hadLegacySidecar) {
      await unlinkIfExists(this._payloadsPath(fileId))
    }
  }

  // -------------------------------------------------------------------------
  // Fulltext persistence, WAL, tiered LFS1 segments & K-way compaction
  // -------------------------------------------------------------------------

  async _readFtManifest(fileId) {
    let bytes
    try {
      bytes = await fs.readFile(this._ftManifestPath(fileId))
    } catch (error) {
      if (error && error.code === 'ENOENT') {
        return null
      }
      throw error
    }
    const parsed = decodeEnvelope(bytes, `fulltext manifest (${fileId})`)
    if (!parsed || typeof parsed !== 'object' || !Array.isArray(parsed.segments)) {
      throw new Error(`corrupt luna-store fulltext manifest (${fileId}): missing segments`)
    }
    return {
      version: ENVELOPE_VERSION,
      namespace: typeof parsed.namespace === 'string' ? parsed.namespace : '',
      nextSegId: typeof parsed.nextSegId === 'number' ? parsed.nextSegId : 1,
      segments: parsed.segments.map((s) => ({
        id: s.id,
        file: s.file,
        delFile: s.delFile,
        docCount: s.docCount || 0,
        deletedCount: s.deletedCount || 0,
        diskBytes: s.diskBytes || 0,
      })),
      memDocs: typeof parsed.memDocs === 'number' ? parsed.memDocs : 0,
      count: typeof parsed.count === 'number' ? parsed.count : 0,
      deleted: typeof parsed.deleted === 'number' ? parsed.deleted : 0,
      updatedAt: typeof parsed.updatedAt === 'number' ? parsed.updatedAt : 0,
    }
  }

  async _writeFtManifest(namespace, fileId, manifest, writeCatalogNow = true) {
    manifest.updatedAt = Date.now()
    const payload = encodeEnvelope(manifest)
    await atomicWriteFile(this._ftManifestPath(fileId), payload)

    let totalDiskBytes = 0
    for (const seg of manifest.segments) {
      totalDiskBytes += seg.diskBytes || 0
    }
    this._catalog.fulltextNamespaces[namespace] = {
      fileId,
      count: manifest.count,
      deleted: manifest.deleted,
      segments: manifest.segments.length,
      memDocs: manifest.memDocs,
      diskBytes: totalDiskBytes,
      updatedAt: manifest.updatedAt,
    }
    if (writeCatalogNow) {
      await this._writeCatalog()
    }
  }

  async _computeFtDiskBytes(fileId, manifest) {
    const dir = this._ftNamespaceDir(fileId)
    let total = await statSizeIfExists(this._ftManifestPath(fileId))
    total += await statSizeIfExists(this._ftWalPath(fileId))
    if (manifest && Array.isArray(manifest.segments)) {
      for (const seg of manifest.segments) {
        total += await statSizeIfExists(path.join(dir, seg.file))
        if (seg.delFile) {
          total += await statSizeIfExists(path.join(dir, seg.delFile))
        }
      }
    }
    return total
  }

  async _persistDirtyDels(fileId, manifest, dirtyDels) {
    if (!dirtyDels || dirtyDels.length === 0) return
    const dir = this._ftNamespaceDir(fileId)
    for (const d of dirtyDels) {
      const seg = manifest.segments.find((s) => s.id === d.segId)
      if (!seg) continue
      seg.deletedCount = d.deletedCount
      await atomicWriteFile(path.join(dir, seg.delFile), d.bytes)
    }
  }

  async _ensureFtLoaded(namespace, createIfMissing) {
    const existing = this._ftLoaded.get(namespace)
    if (existing) {
      if (!this._useWorker || this._host.isActive) {
        return existing
      }
      this._ftLoaded.delete(namespace)
    }

    const catEntry = this._catalog.fulltextNamespaces[namespace]
    const fileId = catEntry ? catEntry.fileId : namespaceToFileId(namespace)
    let manifest = await this._readFtManifest(fileId)

    if (!manifest && !createIfMissing) {
      return null
    }

    const nsDir = this._ftNamespaceDir(fileId)
    if (!manifest) {
      await fs.mkdir(nsDir, { recursive: true })
      manifest = {
        version: ENVELOPE_VERSION,
        namespace,
        nextSegId: 1,
        segments: [],
        memDocs: 0,
        count: 0,
        deleted: 0,
        updatedAt: Date.now(),
      }
    }

    // Build segment specs for Worker/local runtime and replay any WAL frames.
    const segSpecs = manifest.segments.map((s) => ({
      id: s.id,
      filePath: path.join(nsDir, s.file),
      delPath: path.join(nsDir, s.delFile),
      docCount: s.docCount,
    }))
    const wal = await readWalFrames(this._ftWalPath(fileId))
    const ftOptions = {
      cjkUnigrams: this._cjkUnigrams,
      cacheBytes: this._cacheBytes,
    }

    let openRes
    let runtime
    if (this._useWorker) {
      const handleId = this._host.allocHandleId()
      openRes = await this._host.call('ftOpen', handleId, {
        options: ftOptions,
        segments: segSpecs,
        walOps: wal.ops,
      })
      runtime = { handleId, fileId, manifest }
    } else {
      const binding = getBinding(this._scalar)
      const rt = new FtNamespaceRuntime(binding, ftOptions)
      openRes = rt.open(segSpecs, wal.ops)
      runtime = { rt, fileId, manifest }
    }

    manifest.count = openRes.count
    manifest.deleted = openRes.deleted
    manifest.memDocs = openRes.memDocs

    // If WAL replay recovered uncommitted tombstones or crashed partial tail bytes,
    // persist dirty `.del` files and refresh manifest cleanly.
    if (openRes.dirtyDels && openRes.dirtyDels.length > 0) {
      await this._persistDirtyDels(fileId, manifest, openRes.dirtyDels)
      await this._writeFtManifest(namespace, fileId, manifest, true)
    } else if (wal.ops.length > 0 && (!catEntry || catEntry.count !== manifest.count)) {
      await this._writeFtManifest(namespace, fileId, manifest, true)
    }

    this._ftLoaded.set(namespace, runtime)
    return runtime
  }

  async _dropFtLoaded(namespace) {
    const runtime = this._ftLoaded.get(namespace)
    if (!runtime) return
    this._ftLoaded.delete(namespace)
    if (this._useWorker) {
      if (this._host.isActive) {
        await this._host.call('ftClose', runtime.handleId).catch(() => {})
      }
    } else if (runtime.rt) {
      runtime.rt.close()
    }
  }

  async _ftFlushLocked(namespace, runtime) {
    const { fileId, manifest } = runtime
    const flushed = this._useWorker
      ? await this._host.call('ftFlush', runtime.handleId)
      : runtime.rt.flushMem()

    if (!flushed || flushed.docCount === 0 || !flushed.bytes || flushed.bytes.byteLength === 0) {
      return false
    }

    const nsDir = this._ftNamespaceDir(fileId)
    const segId = manifest.nextSegId
    manifest.nextSegId += 1
    const names = formatSegName(segId)
    const segPath = path.join(nsDir, names.file)
    const delPath = path.join(nsDir, names.delFile)

    await atomicWriteFile(segPath, flushed.bytes)

    const summary = this._useWorker
      ? await this._host.call('ftAttachSegment', runtime.handleId, {
          spec: { id: segId, filePath: segPath, delPath, docCount: flushed.docCount },
        })
      : runtime.rt.attachSegment({
          id: segId,
          filePath: segPath,
          delPath,
          docCount: flushed.docCount,
        })

    manifest.segments.push({
      id: segId,
      file: names.file,
      delFile: names.delFile,
      docCount: flushed.docCount,
      deletedCount: 0,
      diskBytes: flushed.bytes.byteLength,
    })
    manifest.count = summary.count
    manifest.deleted = summary.deleted
    manifest.memDocs = summary.memDocs

    await this._writeFtManifest(namespace, fileId, manifest, true)
    // Truncate WAL now that MemSegment is durably persisted in `seg_XXXXXX.lfs` + `manifest.json`!
    await atomicWriteFile(this._ftWalPath(fileId), Buffer.alloc(0))
    return true
  }

  async _ftMergeLocked(namespace, runtime) {
    const { fileId, manifest } = runtime
    if (manifest.segments.length === 0) {
      return false
    }

    const oldSegments = manifest.segments.slice()
    const nsDir = this._ftNamespaceDir(fileId)
    const merged = this._useWorker
      ? await this._host.call('ftMerge', runtime.handleId)
      : runtime.rt.mergeAllSegments()

    let newSpec = null
    let newEntry = null
    if (merged && merged.docCount > 0 && merged.bytes && merged.bytes.byteLength > 0) {
      const segId = manifest.nextSegId
      manifest.nextSegId += 1
      const names = formatSegName(segId)
      const segPath = path.join(nsDir, names.file)
      const delPath = path.join(nsDir, names.delFile)
      await atomicWriteFile(segPath, merged.bytes)
      newSpec = { id: segId, filePath: segPath, delPath, docCount: merged.docCount }
      newEntry = {
        id: segId,
        file: names.file,
        delFile: names.delFile,
        docCount: merged.docCount,
        deletedCount: 0,
        diskBytes: merged.bytes.byteLength,
      }
    }

    const summary = this._useWorker
      ? await this._host.call('ftSwapMerged', runtime.handleId, { spec: newSpec })
      : runtime.rt.swapMergedSegment(newSpec)

    manifest.segments = newEntry ? [newEntry] : []
    manifest.count = summary.count
    manifest.deleted = summary.deleted
    manifest.memDocs = summary.memDocs

    await this._writeFtManifest(namespace, fileId, manifest, true)

    // Remove superseded `.lfs` and `.del` segment files after manifest commit.
    await Promise.all(
      oldSegments.flatMap((s) => [
        unlinkIfExists(path.join(nsDir, s.file)),
        unlinkIfExists(path.join(nsDir, s.delFile)),
      ]),
    )
    return true
  }

  async _maybeCompactFt(namespace, runtime) {
    const { manifest } = runtime
    if (manifest.memDocs >= this._flushThreshold) {
      await this._ftFlushLocked(namespace, runtime)
    }
    if (manifest.segments.length === 0) return

    let totalSegDocs = 0
    let totalSegDeleted = 0
    for (const s of manifest.segments) {
      totalSegDocs += s.docCount
      totalSegDeleted += s.deletedCount
    }
    const tooManySegments = manifest.segments.length > this._mergeSegmentThreshold
    const highTombstoneRatio = totalSegDocs > 0 && (totalSegDeleted / totalSegDocs) > this._tombstoneRatioThreshold

    if (tooManySegments || highTombstoneRatio) {
      await this._ftMergeLocked(namespace, runtime)
    }
  }

  async _upsertFulltextUnlocked(namespace, items) {
    if (typeof namespace !== 'string') {
      throw new TypeError('namespace must be a string')
    }
    const normalized = validateFulltextItems(items)
    await this._ensureInitialized()
    if (normalized.length === 0) return

    const runtime = await this._ensureFtLoaded(namespace, true)
    const { fileId, manifest } = runtime
    const isNewCatalogEntry = !this._catalog.fulltextNamespaces[namespace]

    // Append WAL frame before applying to runtime so crashes replay cleanly.
    const nsDir = this._ftNamespaceDir(fileId)
    await fs.mkdir(nsDir, { recursive: true })
    const frame = encodeWalFrame({ op: 'upsert', items: normalized })
    await fs.appendFile(this._ftWalPath(fileId), frame)

    const res = this._useWorker
      ? await this._host.call('ftUpsert', runtime.handleId, { items: normalized })
      : runtime.rt.upsert(normalized)

    await this._persistDirtyDels(fileId, manifest, res.dirtyDels)
    manifest.count = res.count
    manifest.deleted = res.deleted
    manifest.memDocs = res.memDocs

    await this._writeFtManifest(namespace, fileId, manifest, isNewCatalogEntry)
    await this._maybeCompactFt(namespace, runtime)
  }

  async _searchFulltextUnlocked(namespace, query, options = {}) {
    if (typeof namespace !== 'string') {
      throw new TypeError('namespace must be a string')
    }
    if (typeof query !== 'string') {
      throw new TypeError('query must be a string')
    }

    const topK = options && options.topK !== undefined ? options.topK : 10
    const offset = options && options.offset !== undefined ? options.offset : 0
    const filter = options && options.filter !== undefined ? options.filter : null
    const includePayload = options && options.includePayload !== undefined
      ? Boolean(options.includePayload)
      : true

    if (!Number.isInteger(topK) || topK < 0) {
      throw new TypeError('topK must be a non-negative integer')
    }
    if (!Number.isInteger(offset) || offset < 0) {
      throw new TypeError('offset must be a non-negative integer')
    }

    const isFnFilter = typeof filter === 'function'
    const isStructuredFilter = filter !== null && typeof filter === 'object' && !Array.isArray(filter)
    if (filter !== null && !isFnFilter && !isStructuredFilter) {
      throw new TypeError('filter must be a function or a structured filter object')
    }

    await this._ensureInitialized()
    if (topK === 0) return []

    const runtime = await this._ensureFtLoaded(namespace, false)
    if (!runtime || runtime.manifest.count === 0) {
      return []
    }

    const baseOpts = {
      boost: options && options.boost ? options.boost : undefined,
      loose: Boolean(options && options.loose),
      cjkUnigrams: options && options.cjkUnigrams !== undefined
        ? Boolean(options.cjkUnigrams)
        : this._cjkUnigrams,
      queryTokens: options && options.queryTokens ? options.queryTokens : undefined,
      k1: options && options.k1 !== undefined ? options.k1 : undefined,
      b: options && options.b !== undefined ? options.b : undefined,
      includePayload,
    }

    const runSearch = (opts) => (
      this._useWorker
        ? this._host.call('ftSearch', runtime.handleId, { query, options: opts })
        : runtime.rt.search(query, opts)
    )

    // Fast path 1 & 2: No filter or structured `#1135` filter pushed into Rust!
    if (!isFnFilter) {
      return runSearch({
        ...baseOpts,
        topK,
        offset,
        filter: isStructuredFilter ? filter : undefined,
      })
    }

    // Legacy JS callback filter: adaptive overfetch with payload decoding.
    const total = runtime.manifest.count
    const needed = offset + topK
    let fetchK = Math.min(total, Math.max(needed * 4, 32))

    while (true) {
      const hits = await runSearch({
        ...baseOpts,
        topK: fetchK,
        offset: 0,
        includePayload: true,
      })
      const matched = []
      for (let i = 0; i < hits.length; i += 1) {
        const hit = hits[i]
        const payload = 'payload' in hit ? hit.payload : undefined
        if (filter(payload, hit.id)) {
          matched.push(includePayload ? hit : { id: hit.id, score: hit.score })
          if (matched.length >= needed) {
            break
          }
        }
      }
      if (matched.length >= needed || hits.length < fetchK || fetchK >= total) {
        return matched.slice(offset, needed)
      }
      fetchK = Math.min(total, fetchK * 4)
    }
  }

  async _removeFulltextUnlocked(namespace, ids) {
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
    if (ids.length === 0) return

    const runtime = await this._ensureFtLoaded(namespace, false)
    if (!runtime) return

    const { fileId, manifest } = runtime
    const frame = encodeWalFrame({ op: 'remove', ids })
    await fs.appendFile(this._ftWalPath(fileId), frame)

    const res = this._useWorker
      ? await this._host.call('ftRemove', runtime.handleId, { ids })
      : runtime.rt.remove(ids)

    await this._persistDirtyDels(fileId, manifest, res.dirtyDels)
    manifest.count = res.count
    manifest.deleted = res.deleted
    manifest.memDocs = res.memDocs

    if (manifest.count === 0) {
      await this._clearFulltextUnlocked(namespace)
      return
    }

    await this._writeFtManifest(namespace, fileId, manifest, true)
    await this._maybeCompactFt(namespace, runtime)
  }

  async _clearFulltextUnlocked(namespace) {
    if (typeof namespace !== 'string') {
      throw new TypeError('namespace must be a string')
    }
    await this._ensureInitialized()
    const catEntry = this._catalog.fulltextNamespaces[namespace]
    const fileId = catEntry ? catEntry.fileId : namespaceToFileId(namespace)
    await this._dropFtLoaded(namespace)
    if (catEntry) {
      delete this._catalog.fulltextNamespaces[namespace]
      await this._writeCatalog()
    }
    await fs.rm(this._ftNamespaceDir(fileId), { recursive: true, force: true }).catch(() => {})
  }

  async _statsFulltextUnlocked(namespace, options = {}) {
    const live = Boolean(options && options.live)
    await this._ensureInitialized()

    const catEntry = this._catalog.fulltextNamespaces[namespace]
    const fileId = catEntry ? catEntry.fileId : namespaceToFileId(namespace)
    let runtime = this._ftLoaded.get(namespace) || null
    if (runtime && this._useWorker && !this._host.isActive) {
      this._ftLoaded.delete(namespace)
      runtime = null
    }

    const manifest = runtime ? runtime.manifest : await this._readFtManifest(fileId)
    if (!manifest) {
      return {
        namespace,
        exists: false,
        count: 0,
        docCount: 0,
        deleted: 0,
        memDocs: 0,
        segments: 0,
        bytes: 0,
        loaded: false,
      }
    }

    const diskBytes = await this._computeFtDiskBytes(fileId, manifest)

    // Cold stats (<1ms): read manifest + fs.stat without opening segments or waking Worker!
    if (!runtime && !live) {
      let totalSegDocs = 0
      for (const s of manifest.segments) {
        totalSegDocs += s.docCount
      }
      return {
        namespace,
        exists: true,
        count: manifest.count,
        docCount: totalSegDocs + manifest.memDocs,
        deleted: manifest.deleted,
        memDocs: manifest.memDocs,
        segments: manifest.segments.length,
        bytes: diskBytes,
        loaded: false,
        updatedAt: manifest.updatedAt,
      }
    }

    if (!runtime) {
      runtime = await this._ensureFtLoaded(namespace, false)
    }
    const liveStats = this._useWorker
      ? await this._host.call('ftStats', runtime.handleId)
      : runtime.rt.stats()

    return {
      namespace,
      exists: true,
      count: liveStats.count,
      docCount: liveStats.docCount,
      deleted: liveStats.deleted,
      memDocs: liveStats.memDocs,
      segments: liveStats.segmentCount,
      termCount: liveStats.termCount,
      memoryBytes: liveStats.memoryBytes,
      bytes: diskBytes,
      loaded: true,
      updatedAt: manifest.updatedAt,
    }
  }

  /**
   * Explicitly flush any buffered in-memory fulltext documents (`MemSegment`)
   * into an immutable `LFS1` segment and truncate the WAL.
   */
  flush(namespace) {
    return this._enqueue(async () => {
      if (typeof namespace !== 'string') {
        throw new TypeError('namespace must be a string')
      }
      await this._ensureInitialized()
      const runtime = await this._ensureFtLoaded(namespace, false)
      if (!runtime) return false
      return this._ftFlushLocked(namespace, runtime)
    })
  }

  /**
   * Explicitly flush + K-way merge all fulltext segments in `namespace` into a
   * single compacted, tombstone-free `LFS1` segment.
   */
  compact(namespace) {
    return this._enqueue(async () => {
      if (typeof namespace !== 'string') {
        throw new TypeError('namespace must be a string')
      }
      await this._ensureInitialized()
      const runtime = await this._ensureFtLoaded(namespace, false)
      if (!runtime) return false
      if (runtime.manifest.memDocs > 0) {
        await this._ftFlushLocked(namespace, runtime)
      }
      return this._ftMergeLocked(namespace, runtime)
    })
  }

  /**
   * Upsert documents into the fulltext engine (available in `'fulltext'` and `'hybrid'` modes).
   */
  upsertFulltext(namespace, items) {
    return this._enqueue(() => this._upsertFulltextUnlocked(namespace, items))
  }

  /**
   * Search the fulltext engine (available in `'fulltext'` and `'hybrid'` modes).
   */
  searchFulltext(namespace, query, options = {}) {
    return this._enqueue(() => this._searchFulltextUnlocked(namespace, query, options))
  }

  /**
   * Upsert a batch of items carrying BOTH dense vectors and fulltext fields
   * (plus optional shared structured metadata `payload`) into a `'hybrid'` store.
   */
  upsertHybrid(namespace, items) {
    return this._enqueue(async () => {
      if (typeof namespace !== 'string') {
        throw new TypeError('namespace must be a string')
      }
      if (!Array.isArray(items)) {
        throw new TypeError('items must be an array')
      }
      if (items.length === 0) return

      // Validate both vector and fulltext views upfront before mutating either side.
      const vecItems = new Array(items.length)
      const ftItems = new Array(items.length)
      for (let i = 0; i < items.length; i += 1) {
        const item = items[i]
        if (!item || typeof item !== 'object') {
          throw new TypeError(`hybrid item at index ${i} must be an object`)
        }
        if (typeof item.id !== 'string') {
          throw new TypeError(`hybrid item at index ${i} must have a string id`)
        }
        validateEmbeddingVector(
          item.embedding,
          `embedding for id ${JSON.stringify(item.id)}`,
        )
        vecItems[i] = {
          id: item.id,
          embedding: item.embedding,
          payload: item.payload,
        }
        ftItems[i] = {
          id: item.id,
          fields: item.fields,
          text: item.text,
          tokens: item.tokens,
          payload: item.payload,
        }
      }
      validateFulltextItems(ftItems)

      await this._upsertVectorUnlocked(namespace, vecItems)
      await this._upsertFulltextUnlocked(namespace, ftItems)
    })
  }

  /**
   * Execute a hybrid vector + fulltext BM25F search over `namespace` and fuse
   * rankings using RRF (default `k = 60`) or Linear normalization.
   */
  hybridSearch(namespace, options = {}) {
    return this._enqueue(async () => {
      if (typeof namespace !== 'string') {
        throw new TypeError('namespace must be a string')
      }
      if (!options || typeof options !== 'object') {
        throw new TypeError('hybridSearch requires an options object')
      }

      const topK = options.topK !== undefined ? options.topK : 10
      const offset = options.offset !== undefined ? options.offset : 0
      if (!Number.isInteger(topK) || topK < 0) {
        throw new TypeError('topK must be a non-negative integer')
      }
      if (!Number.isInteger(offset) || offset < 0) {
        throw new TypeError('offset must be a non-negative integer')
      }
      if (topK === 0) return []

      const needed = offset + topK
      const vectorTopK = options.vectorTopK !== undefined
        ? options.vectorTopK
        : Math.max(needed * 3, 50)
      const textTopK = options.textTopK !== undefined
        ? options.textTopK
        : Math.max(needed * 3, 50)
      const includePayload = options.includePayload !== undefined
        ? Boolean(options.includePayload)
        : true

      const hasVec = options.embedding !== undefined && options.embedding !== null
      const hasText = typeof options.query === 'string' && options.query.trim().length > 0
      if (!hasVec && !hasText) {
        return []
      }

      const vectorHits = hasVec
        ? await this._searchVectorUnlocked(namespace, options.embedding, {
            topK: vectorTopK,
            offset: 0,
            exact: options.exact,
            filter: options.filter,
          })
        : []

      const textHits = hasText
        ? await this._searchFulltextUnlocked(namespace, options.query, {
            topK: textTopK,
            offset: 0,
            boost: options.boost,
            loose: options.loose,
            queryTokens: options.queryTokens,
            cjkUnigrams: options.cjkUnigrams,
            filter: options.filter,
            includePayload,
          })
        : []

      if (vectorHits.length === 0 && textHits.length === 0) {
        return []
      }

      const payloadsById = new Map()
      if (includePayload) {
        for (const h of vectorHits) {
          if ('payload' in h && h.payload !== undefined) {
            payloadsById.set(h.id, h.payload)
          }
        }
        for (const h of textHits) {
          if (!payloadsById.has(h.id) && 'payload' in h && h.payload !== undefined) {
            payloadsById.set(h.id, h.payload)
          }
        }
      }

      const fuseOpts = {
        method: options.fusion || options.method || 'rrf',
        k: options.rrfK !== undefined ? options.rrfK : options.k,
        vectorWeight: options.vectorWeight,
        textWeight: options.textWeight,
        alpha: options.alpha,
        metric: this._metric,
        topK,
        offset,
      }

      const fused = this._useWorker
        ? await this._host.call('fuseRankings', 0, {
            vectorHits: vectorHits.map((h) => ({ id: h.id, score: h.score })),
            textHits: textHits.map((h) => ({ id: h.id, score: h.score })),
            options: fuseOpts,
          })
        : getBinding(this._scalar).fuseRankings(vectorHits, textHits, fuseOpts)

      if (!includePayload) {
        return fused
      }
      return fused.map((hit) => {
        if (payloadsById.has(hit.id)) {
          return { ...hit, payload: payloadsById.get(hit.id) }
        }
        return hit
      })
    })
  }

  /**
   * Upsert a batch of items into a namespace.
   * - In `'vector'` / `'hybrid'` mode: vectors + optional payloads.
   * - In `'fulltext'` mode: fulltext documents (`{ id, fields, tokens?, payload? }`).
   */
  upsert(namespace, items) {
    if (this._mode === 'fulltext') {
      return this._enqueue(() => this._upsertFulltextUnlocked(namespace, items))
    }
    return this._enqueue(() => this._upsertVectorUnlocked(namespace, items))
  }

  async _upsertVectorUnlocked(namespace, items) {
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
      const payloads = new Array(count)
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

        ids[i] = item.id
        payloads[i] = cloneJsonPayload(item.payload, item.id)

        const base = i * expectedDim
        if (emb instanceof Float32Array) {
          packed.set(emb, base)
        } else {
          for (let j = 0; j < expectedDim; j += 1) {
            packed[base + j] = emb[j]
          }
        }
      }

      // Phase 2: Hydrate or create engine handle and apply batch (vectors + payloads in Rust).
      const runtime = await this._ensureNamespaceLoaded(namespace, true)
      const metric = existingMeta ? existingMeta.metric : this._metric

      let newSize
      let newDim
      let liveStats
      if (this._useWorker) {
        const res = await this._host.call(
          'upsertFlatWithPayloads',
          runtime.handleId,
          { ids, data: packed, dim: expectedDim, payloads },
          [packed.buffer],
        )
        newSize = res.size
        newDim = res.dimension
        liveStats = res.stats
      } else {
        runtime.db.upsertFlatWithPayloads(ids, packed, expectedDim, payloads)
        liveStats = runtime.db.stats()
        newSize = liveStats.size
        newDim = liveStats.dimension
      }

      // Phase 3: Persist unified v3 snapshot + catalog summary atomically.
      try {
        await this._persistNamespace(namespace, runtime, metric, newDim, newSize, liveStats)
      } catch (error) {
        // Drop mutated in-memory state so subsequent operations reload last committed disk state.
        await this._dropLoaded(namespace)
        throw error
      }
  }

  /**
   * Search a namespace:
   * - In `'vector'` / `'hybrid'` mode: vector nearest-neighbor search.
   * - In `'fulltext'` mode: BM25F fulltext search (`search(namespace, query, options)`).
   */
  search(namespace, queryOrEmbedding, options = {}) {
    if (this._mode === 'fulltext') {
      return this._enqueue(() => this._searchFulltextUnlocked(namespace, queryOrEmbedding, options))
    }
    return this._enqueue(() => this._searchVectorUnlocked(namespace, queryOrEmbedding, options))
  }

  async _searchVectorUnlocked(namespace, embedding, options = {}) {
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

      const isFnFilter = typeof filter === 'function'
      const isStructuredFilter = filter !== null && typeof filter === 'object' && !Array.isArray(filter)
      if (filter !== null && !isFnFilter && !isStructuredFilter) {
        throw new TypeError('filter must be a function or a structured filter object')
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

      const runSearch = async (k, useExact, searchOpts) => {
        if (this._useWorker) {
          const copy = queryTyped.slice()
          const op = useExact ? 'searchExact' : 'search'
          return this._host.call(
            op,
            runtime.handleId,
            { query: copy, k, options: searchOpts },
            [copy.buffer],
          )
        }
        return useExact
          ? runtime.db.searchExact(queryTyped, k, searchOpts)
          : runtime.db.search(queryTyped, k, searchOpts)
      }

      // Fast path 1: No filter -> single hop with offset + payload decoding in Rust.
      if (!filter) {
        const res = await runSearch(topK, exactOverride, { offset, includePayload: true })
        return res.neighbors.map(neighborToHit)
      }

      // Fast path 2: Structured filter -> single hop bitset pushdown in Rust!
      if (isStructuredFilter) {
        const res = await runSearch(topK, exactOverride, {
          filter,
          offset,
          includePayload: true,
        })
        return res.neighbors.map(neighborToHit)
      }

      // Legacy path: JS callback filter with adaptive overfetch + exact fallback,
      // requesting payloads from Rust without retaining a duplicate main-thread Map.
      let fetchK = Math.min(total, Math.max(needed * 4, 32))
      let useExact = exactOverride || fetchK >= Math.ceil(total / 2)

      while (true) {
        const res = await runSearch(fetchK, useExact, { includePayload: true })
        const matched = []
        for (let i = 0; i < res.neighbors.length; i += 1) {
          const neighbor = res.neighbors[i]
          const payload = 'payload' in neighbor ? neighbor.payload : undefined
          if (filter(payload, neighbor.id)) {
            matched.push(neighbor)
            if (matched.length >= needed) {
              break
            }
          }
        }

        if (matched.length >= needed) {
          return matched.slice(offset, needed).map(neighborToHit)
        }

        if (fetchK >= total) {
          if (!res.exact) {
            const exactRes = await runSearch(total, true, { includePayload: true })
            const exactMatched = []
            for (let i = 0; i < exactRes.neighbors.length; i += 1) {
              const neighbor = exactRes.neighbors[i]
              const payload = 'payload' in neighbor ? neighbor.payload : undefined
              if (filter(payload, neighbor.id)) {
                exactMatched.push(neighbor)
                if (exactMatched.length >= needed) {
                  break
                }
              }
            }
            return exactMatched.slice(offset, needed).map(neighborToHit)
          }
          return matched.slice(offset, needed).map(neighborToHit)
        }

        fetchK = Math.min(total, fetchK * 4)
        if (fetchK >= Math.ceil(total / 2)) {
          useExact = true
        }
      }
  }

  /**
   * Remove IDs from a namespace idempotently (missing namespace or missing IDs are ignored).
   */
  remove(namespace, ids) {
    return this._enqueue(async () => {
      if (this._mode === 'fulltext') {
        await this._removeFulltextUnlocked(namespace, ids)
        return
      }
      await this._removeVectorUnlocked(namespace, ids)
      if (this._mode === 'hybrid') {
        await this._removeFulltextUnlocked(namespace, ids)
      }
    })
  }

  async _removeVectorUnlocked(namespace, ids) {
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
      let liveStats
      if (this._useWorker) {
        const res = await this._host.call('remove', runtime.handleId, { ids })
        newSize = res.size
        newDim = res.dimension
        liveStats = res.stats
      } else {
        runtime.db.remove(ids)
        liveStats = runtime.db.stats()
        newSize = liveStats.size
        newDim = liveStats.dimension
      }

      if (newSize === prevCount) {
        return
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
        await this._persistNamespace(namespace, runtime, meta.metric, newDim, newSize, liveStats)
      } catch (error) {
        await this._dropLoaded(namespace)
        throw error
      }
  }

  /**
   * Clear and remove a namespace (idempotent if it does not exist).
   */
  clear(namespace) {
    return this._enqueue(async () => {
      if (typeof namespace !== 'string') {
        throw new TypeError('namespace must be a string')
      }
      if (this._mode === 'fulltext') {
        await this._clearFulltextUnlocked(namespace)
        return
      }
      await this._ensureInitialized()
      const meta = this._catalog.namespaces[namespace]
      if (meta) {
        const fileId = meta.fileId
        delete this._catalog.namespaces[namespace]
        await this._writeCatalog()
        await this._dropLoaded(namespace)
        await Promise.all([
          unlinkIfExists(this._snapshotPath(fileId)),
          unlinkIfExists(this._payloadsPath(fileId)),
        ])
      } else {
        await this._dropLoaded(namespace)
      }
      if (this._mode === 'hybrid') {
        await this._clearFulltextUnlocked(namespace)
      }
    })
  }

  /**
   * Number of documents/vectors stored in `namespace` (0 if missing).
   */
  count(namespace) {
    return this._enqueue(async () => {
      if (typeof namespace !== 'string') {
        throw new TypeError('namespace must be a string')
      }
      await this._ensureInitialized()
      if (this._mode === 'fulltext') {
        const st = await this._statsFulltextUnlocked(namespace, { live: false })
        return st.count
      }
      const meta = this._catalog.namespaces[namespace]
      return meta ? meta.count : 0
    })
  }

  /**
   * Inspect namespace statistics.
   *
   * - Missing namespace: returns `{ namespace, exists: false, count: 0, ... }`.
   * - Cold namespace (`live: false`, default): answers in <1ms from catalog/manifest +
   *   `fs.stat` WITHOUT waking the Worker or deserializing snapshots/segments.
   * - Loaded namespace (or `live: true`): merges live WASM engine metrics.
   */
  stats(namespace, options = {}) {
    return this._enqueue(async () => {
      if (typeof namespace !== 'string') {
        throw new TypeError('namespace must be a string')
      }
      if (this._mode === 'fulltext') {
        return this._statsFulltextUnlocked(namespace, options)
      }
      const vecStats = await this._statsVectorUnlocked(namespace, options)
      if (this._mode === 'hybrid') {
        const ftStats = await this._statsFulltextUnlocked(namespace, options)
        return {
          ...vecStats,
          exists: vecStats.exists || ftStats.exists,
          fulltext: ftStats,
        }
      }
      return vecStats
    })
  }

  async _statsVectorUnlocked(namespace, options = {}) {
      const live = Boolean(options && options.live)

      await this._ensureInitialized()
      const meta = this._catalog.namespaces[namespace]
      const defaultQuant = this._indexOptions.quantization || 'none'

      if (!meta) {
        return {
          namespace,
          exists: false,
          count: 0,
          dimension: 0,
          metric: this._metric,
          exact: true,
          indexed: false,
          quantization: defaultQuant,
          bytes: 0,
          loaded: false,
        }
      }

      let runtime = this._loaded.get(namespace) || null
      if (runtime && this._useWorker && !this._host.isActive) {
        this._loaded.delete(namespace)
        runtime = null
      }

      const snapSize = await statSizeIfExists(this._snapshotPath(meta.fileId))
      const sidecarSize = !meta.embeddedPayloads
        ? await statSizeIfExists(this._payloadsPath(meta.fileId))
        : 0
      const diskBytes = snapSize + sidecarSize || meta.diskBytes || 0

      if (!runtime && !live) {
        const indexed = typeof meta.indexed === 'boolean' ? meta.indexed : false
        const exact = typeof meta.exact === 'boolean' ? meta.exact : (this._exact || !indexed)
        return {
          namespace,
          exists: true,
          count: meta.count,
          dimension: meta.dimension,
          metric: meta.metric,
          exact,
          indexed,
          quantization: meta.quantization || defaultQuant,
          bytes: diskBytes,
          loaded: false,
          updatedAt: meta.updatedAt,
        }
      }

      if (!runtime) {
        runtime = await this._ensureNamespaceLoaded(namespace, false)
      }

      const liveStats = this._useWorker
        ? await this._host.call('stats', runtime.handleId)
        : runtime.db.stats()

      return {
        namespace,
        exists: true,
        count: liveStats.size,
        dimension: liveStats.dimension,
        metric: liveStats.distance,
        exact: liveStats.exact,
        indexed: liveStats.indexed,
        quantization: liveStats.quantization,
        bytes: diskBytes,
        loaded: true,
        updatedAt: meta.updatedAt,
        memoryBytes: liveStats.memoryBytes,
        nlist: liveStats.nlist,
        nprobe: liveStats.nprobe,
        pendingDeletes: liveStats.pendingDeletes,
        payloadCount: liveStats.payloadCount,
        metadataBytes: liveStats.metadataBytes,
        indexedFields: liveStats.indexedFields,
        simd: liveStats.simd,
      }
  }

  /**
   * List all existing namespace names (exact lossless original strings).
   */
  namespaces() {
    return this._enqueue(async () => {
      await this._ensureInitialized()
      if (this._mode === 'fulltext') {
        return Object.keys(this._catalog.fulltextNamespaces)
      }
      if (this._mode === 'hybrid') {
        const set = new Set([
          ...Object.keys(this._catalog.namespaces),
          ...Object.keys(this._catalog.fulltextNamespaces),
        ])
        return Array.from(set)
      }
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
      for (const runtime of this._ftLoaded.values()) {
        if (runtime.rt) {
          runtime.rt.close()
        }
      }
    }
    this._loaded.clear()
    this._ftLoaded.clear()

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

/**
 * Convenience factory creating a persistent paged BM25F fulltext store
 * (`mode: 'fulltext'`) aligned with Issue #1134's `FulltextStore` contract.
 */
function createLunaFulltextStore(options) {
  return new LunaStore({ ...options, mode: 'fulltext' })
}

module.exports = {
  LunaStore,
  createLunaStore,
  createLunaFulltextStore,
}
