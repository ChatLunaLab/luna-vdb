'use strict'

const binding = require('../pkg/nodejs/luna_vdb.js')
const { LunaWorker, createLunaWorker } = require('./worker.cjs')
const { LunaStore, createLunaStore } = require('./store.cjs')

module.exports = {
  LunaVDB: binding.LunaVDB,
  simdBackend: binding.simdBackend,
  version: binding.version,
  isSnapshot: binding.isSnapshot,
  snapshotVersion: binding.snapshotVersion,
  LunaWorker,
  createLunaWorker,
  LunaStore,
  createLunaStore,
}
