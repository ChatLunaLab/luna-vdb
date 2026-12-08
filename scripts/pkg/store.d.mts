export type {
  DistanceMetric,
  LunaOptions,
  LunaStoreItem,
  LunaStoreOptions,
  LunaStoreSearchHit,
  LunaStoreSearchOptions,
} from './types.js'

export { LunaStore, createLunaStore } from './types.js'

import type { LunaStore, createLunaStore } from './types.js'
declare const storeExports: {
  LunaStore: typeof LunaStore
  createLunaStore: typeof createLunaStore
}
export default storeExports
