export type {
  DistanceMetric,
  EmbeddedResource,
  LunaOptions,
  LunaStoreItem,
  LunaStoreOptions,
  LunaStoreSearchHit,
  LunaStoreSearchOptions,
  LunaWorkerOptions,
  Neighbor,
  Resource,
  SearchResult,
  Stats,
} from './types.js'

export {
  LunaVDB,
  LunaWorker,
  createLunaWorker,
  LunaStore,
  createLunaStore,
  isSnapshot,
  simdBackend,
  snapshotVersion,
  version,
} from './types.js'

import type {
  LunaStore,
  LunaVDB,
  LunaWorker,
  createLunaStore,
  createLunaWorker,
  isSnapshot,
  simdBackend,
  snapshotVersion,
  version,
} from './types.js'

declare const nodeExports: {
  LunaVDB: typeof LunaVDB
  LunaWorker: typeof LunaWorker
  createLunaWorker: typeof createLunaWorker
  LunaStore: typeof LunaStore
  createLunaStore: typeof createLunaStore
  isSnapshot: typeof isSnapshot
  simdBackend: typeof simdBackend
  snapshotVersion: typeof snapshotVersion
  version: typeof version
}
export default nodeExports
