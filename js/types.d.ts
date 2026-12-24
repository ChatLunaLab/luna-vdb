/// <reference lib="esnext.disposable" />

import {
  LunaVDB,
  LunaFulltext,
  LunaPagedSegment,
  type EmbeddedResource,
  type LunaOptions,
  type Neighbor,
  type Resource,
  type SearchOptions,
  type SearchResult,
  type Stats,
} from './nodejs/luna_vdb.js'

export type {
  EmbeddedResource,
  LunaOptions,
  Neighbor,
  Resource,
  SearchOptions,
  SearchResult,
  Stats,
}

export { LunaVDB, LunaFulltext, LunaPagedSegment }

export type DistanceMetric = 'cosine' | 'euclidean' | 'dot'
export type QuantizationMode = 'auto' | 'none' | 'sq8' | 'rabitq4'
export type StoreMode = 'vector' | 'fulltext' | 'hybrid'
export type HybridFusionMethod = 'rrf' | 'linear'

/**
 * Minato-aligned structured metadata filter expression pushed directly into
 * Rust/WASM for cost-based bitset pre-filtering.
 */
export interface MetadataFieldOperators {
  $eq?: unknown
  $ne?: unknown
  $in?: readonly unknown[]
  $nin?: readonly unknown[]
  $gt?: number | string
  $gte?: number | string
  $lt?: number | string
  $lte?: number | string
  $exists?: boolean
  $contains?: unknown
  $containsAny?: readonly unknown[]
  $containsAll?: readonly unknown[]
  $not?: MetadataFieldCondition
}

export type MetadataFieldCondition =
  | MetadataFieldOperators
  | string
  | number
  | boolean
  | null
  | readonly unknown[]
  | Record<string, unknown>

export interface MetadataFilter {
  $and?: readonly MetadataFilter[]
  $or?: readonly MetadataFilter[]
  $not?: MetadataFilter
  [fieldPath: string]: MetadataFieldCondition | readonly MetadataFilter[] | MetadataFilter | undefined
}

export interface FulltextItem {
  id: string
  /** Named text fields to tokenize and index for multi-field BM25F. */
  fields?: Record<string, string> | undefined
  /** Convenience single-field text (mapped to `fields: { content: text }`). */
  text?: string | undefined
  /**
   * Optional pre-tokenized fields (`field -> token[]`). When provided, bypasses
   * built-in tokenization so callers can pass `Intl.Segmenter` tokens directly.
   */
  tokens?: Record<string, readonly string[]> | undefined
  /** Optional JSON-compatible structured metadata payload. */
  payload?: unknown
}

export interface FulltextSearchOptions {
  /** Maximum number of hits to return. Default: 10. */
  topK?: number | undefined
  /** Number of leading matched hits to skip. Default: 0. */
  offset?: number | undefined
  /** Dynamic query-time per-field BM25F boost weights (default `1.0`). */
  boost?: Record<string, number> | undefined
  /**
   * Enable loose query expansion: prefix (`len >= 3`, cap 64, weight `0.5`)
   * + 1-edit typo (`len >= 5`, cap 64, weight `0.5`). Default: `false`.
   */
  loose?: boolean | undefined
  /** Emit CJK unigrams in addition to bigrams for query tokenization. */
  cjkUnigrams?: boolean | undefined
  /** Optional pre-tokenized query terms (bypasses built-in tokenizer). */
  queryTokens?: readonly string[] | undefined
  /** Structured `#1135` metadata filter or JS predicate `(payload, id) => boolean`. */
  filter?: MetadataFilter | ((payload: unknown, id: string) => boolean) | undefined
  /** Attach decoded metadata payload on hits. Default: `true` in `LunaStore`. */
  includePayload?: boolean | undefined
  /** BM25F k1 parameter (default `1.2`). */
  k1?: number | undefined
  /** BM25F b parameter (default `0.75`). */
  b?: number | undefined
}

export interface FulltextSearchHit {
  id: string
  score: number
  payload?: unknown
}

export interface FulltextNamespaceStats {
  namespace: string
  exists: boolean
  count: number
  docCount: number
  deleted: number
  memDocs: number
  segments: number
  bytes: number
  loaded: boolean
  updatedAt?: number | undefined
  termCount?: number | undefined
  memoryBytes?: number | undefined
}

export interface HybridItem extends FulltextItem {
  embedding: readonly number[] | Float32Array
}

export interface HybridSearchOptions {
  embedding?: readonly number[] | Float32Array | undefined
  query?: string | undefined
  topK?: number | undefined
  offset?: number | undefined
  vectorTopK?: number | undefined
  textTopK?: number | undefined
  fusion?: HybridFusionMethod | undefined
  rrfK?: number | undefined
  vectorWeight?: number | undefined
  textWeight?: number | undefined
  alpha?: number | undefined
  boost?: Record<string, number> | undefined
  loose?: boolean | undefined
  queryTokens?: readonly string[] | undefined
  cjkUnigrams?: boolean | undefined
  exact?: boolean | undefined
  filter?: MetadataFilter | ((payload: unknown, id: string) => boolean) | undefined
  includePayload?: boolean | undefined
}

export interface HybridSearchHit {
  id: string
  score: number
  vectorScore?: number | undefined
  textScore?: number | undefined
  payload?: unknown
}

export interface FuseRankingsOptions {
  method?: HybridFusionMethod | undefined
  k?: number | undefined
  vectorWeight?: number | undefined
  textWeight?: number | undefined
  alpha?: number | undefined
  metric?: DistanceMetric | undefined
  topK?: number | undefined
  offset?: number | undefined
}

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
  upsertFlatWithPayloads(
    ids: readonly string[],
    data: Float32Array,
    dim: number,
    payloads: readonly unknown[],
  ): Promise<void>
  setPayloads(ids: readonly string[], payloads: readonly unknown[]): Promise<void>
  getPayload(id: string): Promise<unknown>
  remove(ids: readonly string[]): Promise<void>
  clear(): Promise<void>
  compact(): Promise<void>
  search(
    query: Float32Array | readonly number[],
    k: number,
    options?: SearchOptions,
  ): Promise<SearchResult>
  searchExact(
    query: Float32Array | readonly number[],
    k: number,
    options?: SearchOptions,
  ): Promise<SearchResult>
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
  /** Directory on disk where catalog, snapshots, WAL, and LFS1 segments are stored. */
  dir: string
  /** Store mode: `'vector'` (default), `'fulltext'`, or `'hybrid'`. */
  mode?: StoreMode | undefined
  /** Optional provider name (default `'luna-vdb'`). */
  name?: string | undefined
  /** Distance metric for new vector namespaces. Default: `'cosine'`. */
  metric?: DistanceMetric | undefined
  /**
   * When true, vector search uses exact scan / exact pruned search by default.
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
  /**
   * Vector storage quantization mode (`'auto' | 'none' | 'sq8' | 'rabitq4'`).
   * Forwarded into index creation when not overridden in `indexOptions`.
   */
  quantization?: QuantizationMode | undefined
  /** Optional low-level LunaVDB tuning options forwarded when creating/loading indices. */
  indexOptions?: Omit<LunaOptions, 'distance'> | undefined
  /** Emit CJK unigrams in addition to bigrams in fulltext mode. Default: `false`. */
  cjkUnigrams?: boolean | undefined
  /** Flush fulltext `MemSegment` to immutable `.lfs` when buffered docs >= threshold. Default: `2000`. */
  flushThreshold?: number | undefined
  /** Compact fulltext segments via K-way merge when segment count exceeds threshold. Default: `6`. */
  mergeSegmentThreshold?: number | undefined
  /** Compact fulltext segments when tombstone ratio exceeds threshold. Default: `0.30`. */
  tombstoneRatioThreshold?: number | undefined
  /** Bounded LRU block cache size per open `LFS1` segment in bytes. Default: `2 MiB`. */
  cacheBytes?: number | undefined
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
   * Metadata filter:
   * - Structured `MetadataFilter` object: pushed directly into Rust/WASM in one hop
   *   using lazy field indexes and three-regime cost-based pre-filtering.
   * - JS predicate callback `(payload, id) => boolean`: adaptive widening post-filter
   *   with exact fallback.
   */
  filter?: MetadataFilter | ((payload: unknown, id: string) => boolean) | undefined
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

export interface LunaStoreStatsOptions {
  /**
   * When `true`, hydrate the namespace if cold and include live WASM engine
   * metrics. When `false` (default), cold namespaces answer from the
   * catalog/manifest + `fs.stat` without waking the Worker.
   */
  live?: boolean | undefined
}

export interface LunaStoreNamespaceStats {
  namespace: string
  exists: boolean
  count: number
  dimension: number
  metric: DistanceMetric
  exact: boolean
  indexed: boolean
  quantization: string
  /** On-disk snapshot footprint in bytes. */
  bytes: number
  /** `true` when the namespace is currently hydrated in memory. */
  loaded: boolean
  updatedAt?: number | undefined
  /** Populated when `loaded === true`. */
  memoryBytes?: number | undefined
  nlist?: number | undefined
  nprobe?: number | undefined
  pendingDeletes?: number | undefined
  payloadCount?: number | undefined
  metadataBytes?: number | undefined
  indexedFields?: number | undefined
  simd?: string | undefined
  /** Populated in `'hybrid'` mode. */
  fulltext?: FulltextNamespaceStats | undefined
}

export declare class LunaStore {
  constructor(options: LunaStoreOptions)

  readonly dir: string
  readonly name: string
  readonly mode: StoreMode
  readonly metric: DistanceMetric
  readonly isWorkerActive: boolean
  readonly isDisposed: boolean

  upsert(namespace: string, items: readonly LunaStoreItem[] | readonly FulltextItem[]): Promise<void>
  upsertFulltext(namespace: string, items: readonly FulltextItem[]): Promise<void>
  upsertHybrid(namespace: string, items: readonly HybridItem[]): Promise<void>
  search(
    namespace: string,
    embeddingOrQuery: readonly number[] | Float32Array | string,
    options?: LunaStoreSearchOptions | FulltextSearchOptions,
  ): Promise<LunaStoreSearchHit[] | FulltextSearchHit[]>
  searchFulltext(
    namespace: string,
    query: string,
    options?: FulltextSearchOptions,
  ): Promise<FulltextSearchHit[]>
  hybridSearch(
    namespace: string,
    options: HybridSearchOptions,
  ): Promise<HybridSearchHit[]>
  remove(namespace: string, ids: readonly string[]): Promise<void>
  clear(namespace: string): Promise<void>
  flush(namespace: string): Promise<boolean>
  compact(namespace: string): Promise<boolean>
  count(namespace: string): Promise<number>
  stats(
    namespace: string,
    options?: LunaStoreStatsOptions,
  ): Promise<LunaStoreNamespaceStats | FulltextNamespaceStats>
  namespaces(): Promise<string[]>
  listNamespaces(): Promise<string[]>
  dispose(): Promise<void>
  close(): Promise<void>
  [Symbol.asyncDispose](): Promise<void>
}

export interface LunaFulltextStore {
  readonly dir: string
  readonly name: string
  readonly mode: 'fulltext'
  readonly isWorkerActive: boolean
  readonly isDisposed: boolean

  upsert(namespace: string, items: readonly FulltextItem[]): Promise<void>
  search(
    namespace: string,
    query: string,
    options?: FulltextSearchOptions,
  ): Promise<FulltextSearchHit[]>
  remove(namespace: string, ids: readonly string[]): Promise<void>
  clear(namespace: string): Promise<void>
  flush(namespace: string): Promise<boolean>
  compact(namespace: string): Promise<boolean>
  count(namespace: string): Promise<number>
  stats(
    namespace: string,
    options?: LunaStoreStatsOptions,
  ): Promise<FulltextNamespaceStats>
  namespaces(): Promise<string[]>
  listNamespaces(): Promise<string[]>
  dispose(): Promise<void>
  close(): Promise<void>
  [Symbol.asyncDispose](): Promise<void>
}

export declare function createLunaStore(options: LunaStoreOptions): LunaStore
export declare function createLunaFulltextStore(
  options: Omit<LunaStoreOptions, 'mode'>,
): LunaFulltextStore

export declare function fuseRankings(
  vectorHits: readonly { id: string; score: number }[],
  textHits: readonly { id: string; score: number }[],
  options?: FuseRankingsOptions,
): HybridSearchHit[]
export declare function tokenizeText(text: string, cjkUnigrams?: boolean): string[]
export declare function isSnapshot(bytes: Uint8Array | ArrayBuffer): boolean
export declare function simdBackend(): string
export declare function snapshotVersion(bytes: Uint8Array | ArrayBuffer): number
export declare function version(): string
