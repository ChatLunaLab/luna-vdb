export type {
  EmbeddedResource,
  InitInput,
  InitOutput,
  LunaOptions,
  Neighbor,
  Resource,
  SearchResult,
  Stats,
  SyncInitInput,
} from './web-scalar/luna_vdb.js'

export {
  LunaVDB,
  LunaFulltext,
  LunaPagedSegment,
  fuseRankings,
  tokenizeText,
  initSync,
  isSnapshot,
  simdBackend,
  snapshotVersion,
  version,
} from './web-scalar/luna_vdb.js'

import type { InitInput, InitOutput } from './web-scalar/luna_vdb.js'

/**
 * Single-flight Wasm initializer for scalar (non-SIMD) web builds.
 * Concurrent calls share one in-flight Promise; failures reset state so retries succeed.
 */
export declare function init(
  module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>,
): Promise<InitOutput>

export default init
