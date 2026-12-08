'use strict'

const { parentPort, workerData } = require('node:worker_threads')
const path = require('node:path')

if (!parentPort) {
  throw new Error('luna-vdb worker-thread must run inside a Node worker_threads Worker')
}

const bindingPath = workerData && workerData.scalar
  ? path.join(__dirname, '..', 'pkg', 'nodejs-scalar', 'luna_vdb.js')
  : path.join(__dirname, '..', 'pkg', 'nodejs', 'luna_vdb.js')

const binding = require(bindingPath)
const { LunaVDB } = binding

/** @type {Map<number, InstanceType<typeof LunaVDB>>} */
const handles = new Map()

function getHandle(handleId) {
  const db = handles.get(handleId)
  if (!db) {
    throw new Error(`luna-vdb worker handle ${handleId} does not exist`)
  }
  return db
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
        result = {
          size: db.size(),
          dimension: db.dimension(),
          distance: db.distance(),
        }
        break
      }

      case 'restoreInto': {
        const db = getHandle(handleId)
        db.restoreInto(payload.bytes)
        result = {
          size: db.size(),
          dimension: db.dimension(),
          distance: db.distance(),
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
        result = {
          size: db.size(),
          dimension: db.dimension(),
        }
        break
      }

      case 'remove': {
        const db = getHandle(handleId)
        db.remove(payload.ids)
        result = {
          size: db.size(),
          dimension: db.dimension(),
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
        result = db.search(payload.query, payload.k)
        break
      }

      case 'searchExact': {
        const db = getHandle(handleId)
        result = db.searchExact(payload.query, payload.k)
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
        result = undefined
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
