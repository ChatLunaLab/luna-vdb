'use strict'

const binding = require('../pkg/nodejs-scalar/luna_vdb.js')
const { LunaWorker, createLunaWorker } = require('./worker.cjs')
const { LunaStore, createLunaStore } = require('./store.cjs')

class ScalarLunaWorker extends LunaWorker {
  constructor(options = {}) {
    super({ ...options, scalar: true })
  }

  static deserialize(bytes, options = {}) {
    return LunaWorker.deserialize(bytes, { ...options, scalar: true })
  }
}

function createScalarLunaWorker(options = {}) {
  return new ScalarLunaWorker(options)
}

class ScalarLunaStore extends LunaStore {
  constructor(options) {
    super({ ...options, scalar: true })
  }
}

function createScalarLunaStore(options) {
  return new ScalarLunaStore(options)
}

module.exports = {
  LunaVDB: binding.LunaVDB,
  simdBackend: binding.simdBackend,
  version: binding.version,
  isSnapshot: binding.isSnapshot,
  snapshotVersion: binding.snapshotVersion,
  LunaWorker: ScalarLunaWorker,
  createLunaWorker: createScalarLunaWorker,
  LunaStore: ScalarLunaStore,
  createLunaStore: createScalarLunaStore,
}
