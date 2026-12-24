'use strict'

const { Worker } = require('node:worker_threads')
const path = require('node:path')

const WORKER_SCRIPT = path.join(__dirname, 'worker-thread.cjs')

function reconstructError(err) {
  if (!err || typeof err !== 'object') {
    return new Error(String(err))
  }
  const Ctor = err.name === 'TypeError'
    ? TypeError
    : err.name === 'RangeError'
      ? RangeError
      : Error
  const instance = new Ctor(err.message || 'luna-vdb worker error')
  if (err.name && err.name !== instance.name) {
    instance.name = err.name
  }
  if (err.stack) {
    instance.stack = err.stack
  }
  return instance
}

function getBinding(scalar) {
  return scalar
    ? require(path.join(__dirname, 'nodejs-scalar', 'luna_vdb.js'))
    : require(path.join(__dirname, 'nodejs', 'luna_vdb.js'))
}

function toFloat32Query(query) {
  if (query instanceof Float32Array) {
    return query.slice()
  }
  if (Array.isArray(query)) {
    return Float32Array.from(query)
  }
  throw new TypeError('query must be a number[] or Float32Array')
}

function toBytesCopy(bytes) {
  if (bytes instanceof Uint8Array) {
    return bytes.slice()
  }
  if (bytes instanceof ArrayBuffer) {
    return new Uint8Array(bytes.slice(0))
  }
  throw new TypeError('snapshot must be a Uint8Array or an ArrayBuffer')
}

/**
 * Low-level handle-multiplexed Worker host shared by LunaWorker and LunaStore.
 * One Worker thread can hold multiple LunaVDB handles without multiplying OS threads.
 */
class LunaWorkerHost {
  /**
   * @param {{ scalar?: boolean, idleTimeoutMs?: number, callTimeoutMs?: number, onRecycle?: () => Promise<void> | void }} [options]
   */
  constructor(options = {}) {
    this._scalar = Boolean(options.scalar)
    this._idleTimeoutMs = typeof options.idleTimeoutMs === 'number' && options.idleTimeoutMs > 0
      ? options.idleTimeoutMs
      : 0
    this._callTimeoutMs = typeof options.callTimeoutMs === 'number' && options.callTimeoutMs > 0
      ? options.callTimeoutMs
      : 0
    this._onRecycle = typeof options.onRecycle === 'function' ? options.onRecycle : null

    this._worker = null
    this._nextReqId = 1
    this._nextHandleId = 1
    /** @type {Map<number, { resolve: Function, reject: Function, timer: NodeJS.Timeout | null }>} */
    this._pending = new Map()
    this._idleTimer = null
    this._disposed = false
    this._recycling = false
  }

  allocHandleId() {
    const id = this._nextHandleId
    this._nextHandleId += 1
    return id
  }

  get isActive() {
    return this._worker !== null
  }

  get isDisposed() {
    return this._disposed
  }

  _clearIdleTimer() {
    if (this._idleTimer) {
      clearTimeout(this._idleTimer)
      this._idleTimer = null
    }
  }

  _scheduleIdleRecycle() {
    this._clearIdleTimer()
    if (this._disposed || !this._worker || this._idleTimeoutMs <= 0 || this._pending.size > 0 || this._recycling) {
      return
    }
    this._idleTimer = setTimeout(() => {
      this._idleTimer = null
      if (this._disposed || !this._worker || this._pending.size > 0 || this._recycling) {
        return
      }
      this._recycling = true
      Promise.resolve()
        .then(() => (this._onRecycle ? this._onRecycle() : undefined))
        .catch(() => {})
        .finally(() => {
          this._recycling = false
          if (!this._disposed && this._worker && this._pending.size === 0) {
            void this.terminateWorker()
          }
        })
    }, this._idleTimeoutMs)
    if (typeof this._idleTimer.unref === 'function') {
      this._idleTimer.unref()
    }
  }

  _ensureWorker() {
    if (this._disposed) {
      throw new Error('luna-vdb worker has been disposed')
    }
    if (this._worker) {
      return this._worker
    }

    const worker = new Worker(WORKER_SCRIPT, {
      workerData: { scalar: this._scalar },
    })
    this._worker = worker

    worker.on('message', (msg) => {
      const entry = this._pending.get(msg.id)
      if (!entry) return
      this._pending.delete(msg.id)
      if (entry.timer) clearTimeout(entry.timer)

      if (this._pending.size === 0 && this._worker === worker) {
        if (typeof worker.unref === 'function') worker.unref()
        this._scheduleIdleRecycle()
      }

      if (msg.ok) {
        entry.resolve(msg.result)
      } else {
        entry.reject(reconstructError(msg.error))
      }
    })

    worker.on('error', (error) => {
      if (this._worker === worker) {
        this._worker = null
      }
      this._clearIdleTimer()
      this._rejectAll(error)
    })

    worker.on('exit', (code) => {
      if (this._worker === worker) {
        this._worker = null
      }
      this._clearIdleTimer()
      if (this._pending.size > 0) {
        this._rejectAll(new Error(`luna-vdb worker exited unexpectedly with code ${code}`))
      }
    })

    return worker
  }

  _rejectAll(error) {
    for (const entry of this._pending.values()) {
      if (entry.timer) clearTimeout(entry.timer)
      entry.reject(error)
    }
    this._pending.clear()
  }

  /**
   * Send a command to the worker thread.
   * @param {string} op
   * @param {number} handleId
   * @param {unknown} [payload]
   * @param {Transferable[]} [transfer]
   */
  call(op, handleId, payload, transfer) {
    if (this._disposed) {
      return Promise.reject(new Error('luna-vdb worker has been disposed'))
    }
    this._clearIdleTimer()

    let worker
    try {
      worker = this._ensureWorker()
    } catch (error) {
      return Promise.reject(error)
    }

    const id = this._nextReqId
    this._nextReqId += 1

    if (typeof worker.ref === 'function') {
      worker.ref()
    }

    return new Promise((resolve, reject) => {
      let timer = null
      if (this._callTimeoutMs > 0) {
        timer = setTimeout(() => {
          if (!this._pending.has(id)) return
          this._pending.delete(id)
          reject(new Error(`luna-vdb worker operation "${op}" timed out after ${this._callTimeoutMs}ms`))
          void this.terminateWorker()
        }, this._callTimeoutMs)
        if (typeof timer.unref === 'function') {
          timer.unref()
        }
      }

      this._pending.set(id, { resolve, reject, timer })
      try {
        if (transfer && transfer.length > 0) {
          worker.postMessage({ id, op, handleId, payload }, transfer)
        } else {
          worker.postMessage({ id, op, handleId, payload })
        }
      } catch (error) {
        this._pending.delete(id)
        if (timer) clearTimeout(timer)
        if (this._pending.size === 0 && this._worker === worker) {
          if (typeof worker.unref === 'function') worker.unref()
          this._scheduleIdleRecycle()
        }
        reject(error)
      }
    })
  }

  async terminateWorker() {
    this._clearIdleTimer()
    const worker = this._worker
    this._worker = null
    if (this._pending.size > 0) {
      this._rejectAll(new Error('luna-vdb worker terminated'))
    }
    if (worker) {
      await worker.terminate()
    }
  }

  async dispose() {
    if (this._disposed) return
    this._disposed = true
    await this.terminateWorker()
  }

  async close() {
    await this.dispose()
  }
}

/**
 * Non-blocking async wrapper around LunaVDB backed by Node worker_threads
 * (with optional in-process serialized fallback when `worker: false`).
 */
class LunaWorker {
  /**
   * @param {object} [options]
   */
  constructor(options = {}) {
    const {
      worker = true,
      idleTimeoutMs,
      callTimeoutMs,
      scalar = false,
      ...lunaOptions
    } = options || {}

    this._useWorker = Boolean(worker)
    this._scalar = Boolean(scalar)
    this._lunaOptions = lunaOptions
    this._disposed = false
    this._queue = Promise.resolve()

    // In-process handle (when worker: false)
    this._localDb = null

    // Worker-backed handle + optional snapshot kept across idle recycles
    this._handleId = 1
    this._handleInitialized = false
    this._recycledSnapshot = null

    this._host = this._useWorker
      ? new LunaWorkerHost({
          scalar: this._scalar,
          idleTimeoutMs,
          callTimeoutMs,
          onRecycle: () => this._snapshotBeforeRecycle(),
        })
      : null
  }

  static async deserialize(bytes, options = {}) {
    const instance = new LunaWorker(options)
    try {
      await instance._deserializeInitial(bytes, instance._lunaOptions)
      return instance
    } catch (error) {
      await instance.dispose()
      throw error
    }
  }

  get isWorkerActive() {
    return this._host ? this._host.isActive : false
  }

  get isDisposed() {
    return this._disposed
  }

  _assertOpen() {
    if (this._disposed) {
      throw new Error('LunaWorker has been disposed')
    }
  }

  /**
   * Serialize all operations in strict FIFO order so Rust `&mut self` can never alias
   * and idle recycle / dispose cannot race with active calls.
   */
  _enqueue(fn) {
    const run = this._queue.then(() => {
      this._assertOpen()
      return fn()
    })
    this._queue = run.catch(() => {})
    return run
  }

  async _snapshotBeforeRecycle() {
    if (this._disposed || !this._host || !this._host.isActive || !this._handleInitialized) {
      return
    }
    const bytes = await this._host.call('serialize', this._handleId, { compressed: false })
    this._recycledSnapshot = bytes
    this._handleInitialized = false
  }

  async _ensureReady() {
    if (!this._useWorker) {
      if (!this._localDb) {
        const { LunaVDB } = getBinding(this._scalar)
        this._localDb = new LunaVDB(this._lunaOptions)
      }
      return
    }

    if (this._handleInitialized && this._host.isActive) {
      return
    }

    if (this._recycledSnapshot) {
      const copy = this._recycledSnapshot.slice()
      const restoreOpts = { ...this._lunaOptions }
      delete restoreOpts.distance
      await this._host.call(
        'deserialize',
        this._handleId,
        { bytes: copy, options: restoreOpts },
        [copy.buffer],
      )
      this._recycledSnapshot = null
      this._handleInitialized = true
      return
    }

    await this._host.call('create', this._handleId, { options: this._lunaOptions })
    this._handleInitialized = true
  }

  async _deserializeInitial(bytes, lunaOptions) {
    return this._enqueue(async () => {
      if (!this._useWorker) {
        const { LunaVDB } = getBinding(this._scalar)
        if (this._localDb) {
          this._localDb.free()
          this._localDb = null
        }
        this._localDb = LunaVDB.deserialize(bytes, lunaOptions)
        return
      }
      const copy = toBytesCopy(bytes)
      const meta = await this._host.call(
        'deserialize',
        this._handleId,
        { bytes: copy, options: lunaOptions },
        [copy.buffer],
      )
      this._lunaOptions = { ...this._lunaOptions, distance: meta.distance }
      this._handleInitialized = true
      this._recycledSnapshot = null
    })
  }

  index(resource) {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) {
        this._localDb.index(resource)
        return
      }
      await this._host.call('index', this._handleId, { resource })
    })
  }

  add(resource) {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) {
        this._localDb.add(resource)
        return
      }
      await this._host.call('add', this._handleId, { resource })
    })
  }

  upsert(resource) {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) {
        this._localDb.upsert(resource)
        return
      }
      await this._host.call('upsert', this._handleId, { resource })
    })
  }

  upsertFlat(ids, data, dim) {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) {
        this._localDb.upsertFlat(ids, data, dim)
        return
      }
      if (!(data instanceof Float32Array)) {
        throw new TypeError('data must be a Float32Array')
      }
      const copy = data.slice()
      await this._host.call(
        'upsertFlat',
        this._handleId,
        { ids, data: copy, dim },
        [copy.buffer],
      )
    })
  }

  upsertFlatWithPayloads(ids, data, dim, payloads) {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) {
        this._localDb.upsertFlatWithPayloads(ids, data, dim, payloads)
        return
      }
      if (!(data instanceof Float32Array)) {
        throw new TypeError('data must be a Float32Array')
      }
      const copy = data.slice()
      await this._host.call(
        'upsertFlatWithPayloads',
        this._handleId,
        { ids, data: copy, dim, payloads },
        [copy.buffer],
      )
    })
  }

  setPayloads(ids, payloads) {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) {
        this._localDb.setPayloads(ids, payloads)
        return
      }
      await this._host.call('setPayloads', this._handleId, { ids, payloads })
    })
  }

  getPayload(id) {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) {
        return this._localDb.getPayload(id)
      }
      return this._host.call('getPayload', this._handleId, { id })
    })
  }

  remove(ids) {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) {
        this._localDb.remove(ids)
        return
      }
      await this._host.call('remove', this._handleId, { ids })
    })
  }

  clear() {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) {
        this._localDb.clear()
        return
      }
      await this._host.call('clear', this._handleId)
    })
  }

  compact() {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) {
        this._localDb.compact()
        return
      }
      await this._host.call('compact', this._handleId)
    })
  }

  search(query, k, options) {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) {
        return this._localDb.search(query, k, options)
      }
      const typed = toFloat32Query(query)
      return this._host.call(
        'search',
        this._handleId,
        { query: typed, k, options },
        [typed.buffer],
      )
    })
  }

  searchExact(query, k, options) {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) {
        return this._localDb.searchExact(query, k, options)
      }
      const typed = toFloat32Query(query)
      return this._host.call(
        'searchExact',
        this._handleId,
        { query: typed, k, options },
        [typed.buffer],
      )
    })
  }

  setApproximate(approximate) {
    return this._enqueue(async () => {
      this._lunaOptions = { ...this._lunaOptions, approximate }
      await this._ensureReady()
      if (!this._useWorker) {
        this._localDb.setApproximate(approximate)
        return
      }
      await this._host.call('setApproximate', this._handleId, { approximate })
    })
  }

  setNprobe(nprobe) {
    return this._enqueue(async () => {
      this._lunaOptions = { ...this._lunaOptions, nprobe }
      await this._ensureReady()
      if (!this._useWorker) {
        this._localDb.setNprobe(nprobe)
        return
      }
      await this._host.call('setNprobe', this._handleId, { nprobe })
    })
  }

  size() {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) return this._localDb.size()
      return this._host.call('size', this._handleId)
    })
  }

  dimension() {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) return this._localDb.dimension()
      return this._host.call('dimension', this._handleId)
    })
  }

  distance() {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) return this._localDb.distance()
      return this._host.call('distance', this._handleId)
    })
  }

  has(id) {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) return this._localDb.has(id)
      return this._host.call('has', this._handleId, { id })
    })
  }

  stats() {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) return this._localDb.stats()
      return this._host.call('stats', this._handleId)
    })
  }

  serialize(compressed = true) {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) return this._localDb.serialize(compressed)
      return this._host.call('serialize', this._handleId, { compressed })
    })
  }

  restoreInto(bytes) {
    return this._enqueue(async () => {
      await this._ensureReady()
      if (!this._useWorker) {
        this._localDb.restoreInto(bytes)
        this._lunaOptions = { ...this._lunaOptions, distance: this._localDb.distance() }
        return
      }
      const copy = toBytesCopy(bytes)
      const meta = await this._host.call('restoreInto', this._handleId, { bytes: copy }, [copy.buffer])
      this._lunaOptions = { ...this._lunaOptions, distance: meta.distance }
    })
  }

  async dispose() {
    if (this._disposed) return
    this._disposed = true
    this._recycledSnapshot = null
    this._handleInitialized = false

    if (this._localDb) {
      this._localDb.free()
      this._localDb = null
    }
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

function createLunaWorker(options) {
  return new LunaWorker(options)
}

module.exports = {
  LunaWorkerHost,
  LunaWorker,
  createLunaWorker,
}
