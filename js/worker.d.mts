export type {
  EmbeddedResource,
  LunaOptions,
  LunaWorkerOptions,
  MetadataFieldCondition,
  MetadataFieldOperators,
  MetadataFilter,
  Neighbor,
  QuantizationMode,
  Resource,
  SearchOptions,
  SearchResult,
  Stats,
} from './types.js'

export { LunaWorker, createLunaWorker } from './types.js'

import type { LunaWorker, createLunaWorker } from './types.js'
declare const workerExports: {
  LunaWorker: typeof LunaWorker
  createLunaWorker: typeof createLunaWorker
}
export default workerExports
