import { createRequire } from 'node:module'

const require = createRequire(import.meta.url)
const mod = require('./node-scalar.cjs')

export const {
  LunaVDB,
  LunaFulltext,
  LunaPagedSegment,
  fuseRankings,
  tokenizeText,
  simdBackend,
  version,
  isSnapshot,
  snapshotVersion,
  LunaWorker,
  createLunaWorker,
  LunaStore,
  createLunaStore,
  createLunaFulltextStore,
} = mod

export default mod
