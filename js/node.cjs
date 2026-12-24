'use strict'

const binding = require('./nodejs/luna_vdb.js')
const { LunaWorker, createLunaWorker } = require('./worker.cjs')
const { LunaStore, createLunaStore, createLunaFulltextStore } = require('./store.cjs')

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
  LunaWorker,
  createLunaWorker,
  LunaStore,
  createLunaStore,
  createLunaFulltextStore,
}
