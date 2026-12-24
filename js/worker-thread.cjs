'use strict'

const { parentPort, workerData } = require('node:worker_threads')
const path = require('node:path')

if (!parentPort) {
  throw new Error('luna-vdb worker-thread must run inside a Node worker_threads Worker')
}

const bindingPath = workerData && workerData.scalar
  ? path.join(__dirname, 'nodejs-scalar', 'luna_vdb.js')
  : path.join(__dirname, 'nodejs', 'luna_vdb.js')

const binding = require(bindingPath)
const { LunaVDB, fuseRankings } = binding
const { FtNamespaceRuntime } = require('./fulltext-runtime.cjs')

/** @type {Map<number, InstanceType<typeof LunaVDB>>} */
const handles = new Map()

/** @type {Map<number, FtNamespaceRuntime>} */
const ftHandles = new Map()

function getHandle(handleId) {
  const db = handles.get(handleId)
  if (!db) {
    throw new Error(`luna-vdb worker handle ${handleId} does not exist`)
  }
  return db
}

function getFtHandle(handleId) {
  const rt = ftHandles.get(handleId)
  if (!rt) {
    throw new Error(`luna-vdb fulltext worker handle ${handleId} does not exist`)
  }
  return rt
}

function toTransferableBytes(bytes) {
  return bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
    ? bytes
    : bytes.slice()
}

function serializeError(error) {
  if (error instanceof Error) {
    return {
      name: error.name || 'Error',
      message: error.message || String(error),
      stack: error.stack || '',
    }
  }
  return {
    name: 'Error',
    message: String(error),
    stack: '',
  }
}

parentPort.on('message', (msg) => {
  const { id, op, handleId, payload } = msg
  try {
    let result
    const transfer = []

    switch (op) {
      case 'create': {
        const prev = handles.get(handleId)
        if (prev) {
          prev.free()
          handles.delete(handleId)
        }
        const db = new LunaVDB(payload && payload.options)
        handles.set(handleId, db)
        result = undefined
        break
      }

      case 'deserialize': {
        const prev = handles.get(handleId)
        if (prev) {
          prev.free()
          handles.delete(handleId)
        }
        const db = LunaVDB.deserialize(payload.bytes, payload.options)
        handles.set(handleId, db)
        const stats = db.stats()
        result = {
          size: stats.size,
          dimension: stats.dimension,
          distance: stats.distance,
          stats,
        }
        break
      }

      case 'restoreInto': {
        const db = getHandle(handleId)
        db.restoreInto(payload.bytes)
        const stats = db.stats()
        result = {
          size: stats.size,
          dimension: stats.dimension,
          distance: stats.distance,
          stats,
        }
        break
      }

      case 'index': {
        const db = getHandle(handleId)
        db.index(payload.resource)
        result = undefined
        break
      }

      case 'add': {
        const db = getHandle(handleId)
        db.add(payload.resource)
        result = undefined
        break
      }

      case 'upsert': {
        const db = getHandle(handleId)
        db.upsert(payload.resource)
        result = undefined
        break
      }

      case 'upsertFlat': {
        const db = getHandle(handleId)
        db.upsertFlat(payload.ids, payload.data, payload.dim)
        const stats = db.stats()
        result = {
          size: stats.size,
          dimension: stats.dimension,
          stats,
        }
        break
      }

      case 'upsertFlatWithPayloads': {
        const db = getHandle(handleId)
        db.upsertFlatWithPayloads(payload.ids, payload.data, payload.dim, payload.payloads)
        const stats = db.stats()
        result = {
          size: stats.size,
          dimension: stats.dimension,
          stats,
        }
        break
      }

      case 'setPayloads': {
        const db = getHandle(handleId)
        db.setPayloads(payload.ids, payload.payloads)
        result = {
          payloadCount: db.stats().payloadCount,
        }
        break
      }

      case 'getPayload': {
        const db = getHandle(handleId)
        result = db.getPayload(payload.id)
        break
      }

      case 'remove': {
        const db = getHandle(handleId)
        db.remove(payload.ids)
        const stats = db.stats()
        result = {
          size: stats.size,
          dimension: stats.dimension,
          stats,
        }
        break
      }

      case 'clear': {
        const db = getHandle(handleId)
        db.clear()
        result = undefined
        break
      }

      case 'compact': {
        const db = getHandle(handleId)
        db.compact()
        result = undefined
        break
      }

      case 'search': {
        const db = getHandle(handleId)
        result = db.search(payload.query, payload.k, payload.options)
        break
      }

      case 'searchExact': {
        const db = getHandle(handleId)
        result = db.searchExact(payload.query, payload.k, payload.options)
        break
      }

      case 'setApproximate': {
        const db = getHandle(handleId)
        db.setApproximate(payload.approximate)
        result = undefined
        break
      }

      case 'setNprobe': {
        const db = getHandle(handleId)
        db.setNprobe(payload.nprobe)
        result = undefined
        break
      }

      case 'size': {
        result = getHandle(handleId).size()
        break
      }

      case 'dimension': {
        result = getHandle(handleId).dimension()
        break
      }

      case 'distance': {
        result = getHandle(handleId).distance()
        break
      }

      case 'has': {
        result = getHandle(handleId).has(payload.id)
        break
      }

      case 'stats': {
        result = getHandle(handleId).stats()
        break
      }

      case 'serialize': {
        const db = getHandle(handleId)
        const bytes = db.serialize(payload ? payload.compressed : undefined)
        // Return a fresh tightly-backed Uint8Array so transferring its buffer is safe.
        const out = bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
          ? bytes
          : bytes.slice()
        result = out
        transfer.push(out.buffer)
        break
      }

      case 'free': {
        const db = handles.get(handleId)
        if (db) {
          db.free()
          handles.delete(handleId)
        }
        result = undefined
        break
      }

      case 'freeAll': {
        for (const db of handles.values()) {
          db.free()
        }
        handles.clear()
        for (const rt of ftHandles.values()) {
          rt.close()
        }
        ftHandles.clear()
        result = undefined
        break
      }

      // ---- Fulltext & Hybrid RPC ops -------------------------------------

      case 'ftOpen': {
        const prev = ftHandles.get(handleId)
        if (prev) {
          prev.close()
          ftHandles.delete(handleId)
        }
        const rt = new FtNamespaceRuntime(binding, payload && payload.options)
        const openRes = rt.open(
          (payload && payload.segments) || [],
          (payload && payload.walOps) || [],
        )
        ftHandles.set(handleId, rt)
        for (const d of openRes.dirtyDels) {
          d.bytes = toTransferableBytes(d.bytes)
          transfer.push(d.bytes.buffer)
        }
        result = openRes
        break
      }

      case 'ftUpsert': {
        const rt = getFtHandle(handleId)
        const res = rt.upsert(payload.items)
        for (const d of res.dirtyDels) {
          d.bytes = toTransferableBytes(d.bytes)
          transfer.push(d.bytes.buffer)
        }
        result = res
        break
      }

      case 'ftRemove': {
        const rt = getFtHandle(handleId)
        const res = rt.remove(payload.ids)
        for (const d of res.dirtyDels) {
          d.bytes = toTransferableBytes(d.bytes)
          transfer.push(d.bytes.buffer)
        }
        result = res
        break
      }

      case 'ftSearch': {
        const rt = getFtHandle(handleId)
        result = rt.search(payload.query, payload.options)
        break
      }

      case 'ftFlush': {
        const rt = getFtHandle(handleId)
        const flushed = rt.flushMem()
        const out = toTransferableBytes(flushed.bytes)
        result = { bytes: out, docCount: flushed.docCount }
        transfer.push(out.buffer)
        break
      }

      case 'ftAttachSegment': {
        const rt = getFtHandle(handleId)
        result = rt.attachSegment(payload.spec)
        break
      }

      case 'ftMerge': {
        const rt = getFtHandle(handleId)
        const merged = rt.mergeAllSegments()
        const out = toTransferableBytes(merged.bytes)
        result = { bytes: out, docCount: merged.docCount }
        transfer.push(out.buffer)
        break
      }

      case 'ftSwapMerged': {
        const rt = getFtHandle(handleId)
        result = rt.swapMergedSegment(payload ? payload.spec : null)
        break
      }

      case 'ftClear': {
        const rt = getFtHandle(handleId)
        rt.clear()
        result = undefined
        break
      }

      case 'ftStats': {
        const rt = getFtHandle(handleId)
        result = rt.stats()
        break
      }

      case 'ftClose': {
        const rt = ftHandles.get(handleId)
        if (rt) {
          rt.close()
          ftHandles.delete(handleId)
        }
        result = undefined
        break
      }

      case 'fuseRankings': {
        result = fuseRankings(payload.vectorHits, payload.textHits, payload.options)
        break
      }

      default:
        throw new Error(`unknown luna-vdb worker op: ${op}`)
    }

    parentPort.postMessage({ id, ok: true, result }, transfer)
  } catch (error) {
    parentPort.postMessage({ id, ok: false, error: serializeError(error) })
  }
})
