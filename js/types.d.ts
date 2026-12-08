/// <reference lib="esnext.disposable" />

import {
  LunaVDB,
  type EmbeddedResource,
  type LunaOptions,
  type Neighbor,
  type Resource,
  type SearchResult,
  type Stats,
} from '../pkg/nodejs/luna_vdb.js'

export type {
  EmbeddedResource,
  LunaOptions,
  Neighbor,
  Resource,
  SearchResult,
  Stats,
}

export { LunaVDB }

export type DistanceMetric = 'cosine' | 'euclidean' | 'dot'

export interface LunaWorkerOptions extends LunaOptions {
  /** Run operations inside a Node worker_threads Worker. Default: true. */
  worker?: boolean | undefined
  /**
   * Optional idle timeout in milliseconds after which the Worker is terminated
   * to release Wasm linear memory back to the OS (transparently re-spawned and
   * restored on the next operation).
   */
  idleTimeoutMs?: number | undefined
  /** Optional per-call timeout in milliseconds. */
  callTimeoutMs?: number | undefined
  /** Use the scalar (non-SIMD) Wasm build. Default: false. */
  scalar?: boolean | undefined
}

export declare class LunaWorker {
  constructor(options?: LunaWorkerOptions)
  static deserialize(
    bytes: Uint8Array | ArrayBuffer,
    options?: LunaWorkerOptions,
  ): Promise<LunaWorker>

  readonly isWorkerActive: boolean
  readonly isDisposed: boolean

  index(resource: Resource): Promise<void>
  add(resource: Resource): Promise<void>
  upsert(resource: Resource): Promise<void>
  upsertFlat(ids: readonly string[], data: Float32Array, dim: number): Promise<void>
  remove(ids: readonly string[]): Promise<void>
  clear(): Promise<void>
  compact(): Promise<void>
  search(query: Float32Array | readonly number[], k: number): Promise<SearchResult>
  searchExact(query: Float32Array | readonly number[], k: number): Promise<SearchResult>
  setApproximate(approximate: boolean): Promise<void>
  setNprobe(nprobe: number): Promise<void>
  size(): Promise<number>
  dimension(): Promise<number>
  distance(): Promise<string>
  has(id: string): Promise<boolean>
  stats(): Promise<Stats>
  serialize(compressed?: boolean): Promise<Uint8Array>
  restoreInto(bytes: Uint8Array | ArrayBuffer): Promise<void>
  dispose(): Promise<void>
  close(): Promise<void>
  [Symbol.asyncDispose](): Promise<void>
}

export declare function createLunaWorker(options?: LunaWorkerOptions): LunaWorker

export interface LunaStoreOptions {
  /** Directory on disk where catalog, snapshots, and payloads are stored. */
  dir: string
  /** Distance metric for new namespaces. Default: 'cosine'. */
  metric?: DistanceMetric | undefined
  /**
   * When true, search uses exact scan / exact pruned search by default.
   * When false (default), uses calibrated approximate IVF search for large namespaces.
   */
  exact?: boolean | undefined
  /** Run Wasm engine inside a Node worker_threads Worker. Default: true. */
  worker?: boolean | undefined
  /**
   * Optional idle timeout in milliseconds after which the Worker is terminated
   * to release Wasm linear memory back to the OS (reloaded transparently from disk on next call).
   */
  idleTimeoutMs?: number | undefined
  /** Optional per-call timeout in milliseconds. */
  callTimeoutMs?: number | undefined
  /** Use the scalar (non-SIMD) Wasm build. Default: false. */
  scalar?: boolean | undefined
  /** Optional low-level LunaVDB tuning options forwarded when creating/loading indices. */
  indexOptions?: Omit<LunaOptions, 'distance'> | undefined
}

export interface LunaStoreItem {
  id: string
  embedding: readonly number[] | Float32Array
  payload?: unknown
}

export interface LunaStoreSearchOptions {
  /** Maximum number of hits to return. Default: 10. */
  topK?: number | undefined
  /** Number of leading matched hits to skip. Default: 0. */
  offset?: number | undefined
  /** Override exact vs approximate search for this query. */
  exact?: boolean | undefined
  /**
   * Optional host-side metadata filter. When provided, LunaStore adaptively
   * overfetches and falls back to exact full-namespace search on high selectivity
   * to preserve topK recall.
   */
  filter?: ((payload: unknown, id: string) => boolean) | undefined
}

export interface LunaStoreSearchHit {
  id: string
  /**
   * Metric score reported by LunaVDB:
   * - cosine: `1 - cos(u, v)` in `[0, 2]` (smaller = closer)
   * - euclidean: L2 distance `>= 0` (smaller = closer)
   * - dot: raw inner product (larger = closer)
   */
  score: number
  payload?: unknown
}

export declare class LunaStore {
  constructor(options: LunaStoreOptions)

  readonly dir: string
  readonly metric: DistanceMetric
  readonly isWorkerActive: boolean
  readonly isDisposed: boolean

  upsert(namespace: string, items: readonly LunaStoreItem[]): Promise<void>
  search(
    namespace: string,
    embedding: readonly number[] | Float32Array,
    options?: LunaStoreSearchOptions,
  ): Promise<LunaStoreSearchHit[]>
  remove(namespace: string, ids: readonly string[]): Promise<void>
  clear(namespace: string): Promise<void>
  count(namespace: string): Promise<number>
  namespaces(): Promise<string[]>
  listNamespaces(): Promise<string[]>
  dispose(): Promise<void>
  close(): Promise<void>
  [Symbol.asyncDispose](): Promise<void>
}

export declare function createLunaStore(options: LunaStoreOptions): LunaStore

export declare function isSnapshot(bytes: Uint8Array | ArrayBuffer): boolean
export declare function simdBackend(): string
export declare function snapshotVersion(bytes: Uint8Array | ArrayBuffer): number
export declare function version(): string
