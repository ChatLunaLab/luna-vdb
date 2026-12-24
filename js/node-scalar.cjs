'use strict'

const binding = require('./nodejs-scalar/luna_vdb.js')
const { LunaWorker, createLunaWorker } = require('./worker.cjs')
const { LunaStore, createLunaStore, createLunaFulltextStore } = require('./store.cjs')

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

function createScalarLunaFulltextStore(options) {
  return new ScalarLunaStore({ ...options, mode: 'fulltext' })
}

module.exports = {
  LunaVDB: binding.LunaVDB,
  LunaFulltext: binding.LunaFulltext,
  LunaPagedSegment: binding.LunaPagedSegment,
  fuseRankings: binding.fuseRankings,
  tokenizeText: binding.tokenizeText,
  simdBackend: binding.simdBackend,
  version: binding.version,
  isSnapshot: binding.isSnapshot,
  snapshotVersion: binding.snapshotVersion,
  LunaWorker: ScalarLunaWorker,
  createLunaWorker: createScalarLunaWorker,
  LunaStore: ScalarLunaStore,
  createLunaStore: createScalarLunaStore,
  createLunaFulltextStore: createScalarLunaFulltextStore,
}
