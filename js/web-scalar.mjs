import rawInit, {
  initSync as rawInitSync,
  LunaVDB,
  LunaFulltext,
  LunaPagedSegment,
  fuseRankings,
  tokenizeText,
  simdBackend,
  version,
  isSnapshot,
  snapshotVersion,
} from './web-scalar/luna_vdb.js'

let initialized = null
let inFlight = null

/**
 * Single-flight Wasm initializer for scalar (non-SIMD) web builds.
 * - Reuses the in-flight Promise across concurrent callers.
 * - Never re-instantiates or overwrites active Wasm linear memory once initialized.
 * - Resets on failure so a subsequent retry succeeds cleanly.
 */
export function init(module_or_path) {
  if (initialized !== null) {
    return Promise.resolve(initialized)
  }
  if (inFlight !== null) {
    return inFlight
  }

  const promise = Promise.resolve()
    .then(() => rawInit(module_or_path))
    .then(
      (exports) => {
        initialized = exports
        inFlight = null
        return exports
      },
      (error) => {
        inFlight = null
        throw error
      },
    )

  inFlight = promise
  return promise
}

export function initSync(module) {
  if (initialized !== null) {
    return initialized
  }
  const exports = rawInitSync(module)
  initialized = exports
  inFlight = null
  return exports
}

export {
  LunaVDB,
  LunaFulltext,
  LunaPagedSegment,
  fuseRankings,
  tokenizeText,
  simdBackend,
  version,
  isSnapshot,
  snapshotVersion,
}
export default init
