import { createRequire } from 'node:module'

const require = createRequire(import.meta.url)
const mod = require('./node-scalar.cjs')

export const {
  LunaVDB,
  simdBackend,
  version,
  isSnapshot,
  snapshotVersion,
  LunaWorker,
  createLunaWorker,
  LunaStore,
  createLunaStore,
} = mod

export default mod
