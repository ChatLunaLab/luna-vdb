// Comprehensive Node.js runtime test suite for @chatluna/luna-vdb:
//   (a) Simultaneous ESM import + CJS require across multiple entrypoints
//   (b) Concurrent /web init() single-flight + retry after error + linear memory protection
//   (c) Non-blocking Worker test with 4,096 x 384 vectors measuring main-thread event-loop lag
//   (d) Engine semantics: upsert, idempotent remove, atomic batch rejection, strict query validation,
//       cosine distance contract [0, 2] on normalized/unnormalized/zero vectors, snapshot metadata
//   (e) LunaStore restart recovery, lossless namespace isolation (kb:a vs kb_a), high-selectivity
//       filter recall + pagination, idle worker recycle, and atomic CRC-32 integrity verification.

import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'
import { monitorEventLoopDelay } from 'node:perf_hooks'

const require = createRequire(import.meta.url)
const here = path.dirname(fileURLToPath(import.meta.url))
const repoRoot = path.resolve(here, '..', '..')

let passed = 0
let failed = 0

async function test(name, fn) {
  try {
    await fn()
    passed += 1
    console.log(`  ok   ${name}`)
  } catch (error) {
    failed += 1
    console.error(`  FAIL ${name}`)
    console.error(`       ${error && error.stack ? error.stack : error}`)
  }
}

function makeVector(seed, dim) {
  let state = Math.imul(seed ^ 0x9e3779b9, 0x85ebca6b) >>> 0
  state ^= state >>> 13
  state = Math.imul(state, 0xc2b2ae35) >>> 0
  state ^= state >>> 16
  if (state === 0) state = 1
  const out = new Float32Array(dim)
  for (let i = 0; i < dim; i += 1) {
    state ^= state << 13
    state ^= state >>> 17
    state ^= state << 5
    state >>>= 0
    out[i] = state / 0xffffffff - 0.5
  }
  return out
}

async function withTempDir(fn) {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'luna-vdb-test-'))
  try {
    return await fn(dir)
  } finally {
    await fs.rm(dir, { recursive: true, force: true })
  }
}

console.log('luna-vdb runtime, worker, and persistent store test suite')

// ---------------------------------------------------------------------------
// (a) Multi-package ESM + CJS import safety & shared Wasm instance
// ---------------------------------------------------------------------------

await test('(a) simultaneous ESM import + CJS require share one Node Wasm instance with no fetch()', async () => {
  const originalFetch = globalThis.fetch
  let fetchCalled = false
  globalThis.fetch = () => {
    fetchCalled = true
    throw new Error('fetch() must never be called for Node imports')
  }

  try {
    const [
      esmMain,
      esmNode,
      esmWorker,
      esmStore,
      esmScalar,
    ] = await Promise.all([
      import('@chatluna/luna-vdb'),
      import('@chatluna/luna-vdb/node'),
      import('@chatluna/luna-vdb/worker'),
      import('@chatluna/luna-vdb/store'),
      import('@chatluna/luna-vdb/scalar'),
    ])

    const cjsMain = require('@chatluna/luna-vdb')
    const cjsNode = require('@chatluna/luna-vdb/node')
    const cjsWorker = require('@chatluna/luna-vdb/worker')
    const cjsStore = require('@chatluna/luna-vdb/store')
    const cjsScalar = require('@chatluna/luna-vdb/scalar')

    assert.equal(fetchCalled, false, 'Node imports must never invoke fetch()')

    // Exact shared runtime identity across ESM and CJS entrypoints.
    assert.strictEqual(esmMain.LunaVDB, cjsMain.LunaVDB)
    assert.strictEqual(esmNode.LunaVDB, cjsMain.LunaVDB)
    assert.strictEqual(cjsNode.LunaVDB, cjsMain.LunaVDB)
    assert.strictEqual(esmMain.LunaWorker, cjsMain.LunaWorker)
    assert.strictEqual(esmWorker.LunaWorker, cjsWorker.LunaWorker)
    assert.strictEqual(esmMain.LunaWorker, esmWorker.LunaWorker)
    assert.strictEqual(esmMain.LunaStore, cjsMain.LunaStore)
    assert.strictEqual(esmStore.LunaStore, cjsStore.LunaStore)
    assert.strictEqual(esmMain.LunaStore, esmStore.LunaStore)
    assert.strictEqual(esmScalar.LunaVDB, cjsScalar.LunaVDB)
    assert.equal(esmScalar.simdBackend(), 'scalar')

    // Interop: an instance created via ESM works seamlessly alongside CJS calls.
    const db = new esmMain.LunaVDB({ distance: 'cosine' })
    db.upsert({ embeddings: [{ id: 'a', embeddings: [1, 0, 0] }] })
    const snap = db.serialize()
    assert.equal(cjsMain.isSnapshot(snap), true)
    const restored = cjsMain.LunaVDB.deserialize(snap)
    assert.equal(restored.size(), 1)
    assert.equal(restored.search([1, 0, 0], 1).neighbors[0].id, 'a')
    db.free()
    restored.free()
  } finally {
    globalThis.fetch = originalFetch
  }
})

await test('(a) concurrent operations on async LunaWorker (both worker & in-process) never alias &mut self', async () => {
  const { createLunaWorker } = await import('@chatluna/luna-vdb')

  for (const useWorker of [true, false]) {
    const w = createLunaWorker({ distance: 'cosine', worker: useWorker })
    try {
      const ops = []
      for (let i = 0; i < 30; i += 1) {
        ops.push(
          w.upsert({
            embeddings: [{ id: `id-${i % 10}`, embeddings: Array.from(makeVector(i + 1, 16)) }],
          }),
        )
        ops.push(w.search(makeVector(i + 1, 16), 3))
        if (i % 5 === 0) {
          ops.push(w.remove([`id-${(i + 3) % 10}`, 'nonexistent']))
        }
      }
      await Promise.all(ops)
      const size = await w.size()
      assert.ok(size > 0 && size <= 10)
    } finally {
      await w.dispose()
    }
  }
})

// ---------------------------------------------------------------------------
// (b) Concurrent /web init() single-flight + retry after error
// ---------------------------------------------------------------------------

await test('(b) /web init() is single-flight, resets on error for retry, and never overwrites linear memory', async () => {
  const webMod = await import('@chatluna/luna-vdb/web')
  const wasmPath = path.join(repoRoot, 'pkg', 'web', 'luna_vdb_bg.wasm')
  const validBytes = await fs.readFile(wasmPath)

  // 1. Concurrent calls with invalid bytes share the exact same in-flight Promise and both reject.
  const badBytes = new Uint8Array([0, 1, 2, 3, 4])
  const fail1 = webMod.init({ module_or_path: badBytes })
  const fail2 = webMod.init({ module_or_path: badBytes })
  assert.strictEqual(fail1, fail2, 'concurrent init() calls must return the same in-flight Promise')

  const failResults = await Promise.allSettled([fail1, fail2])
  assert.equal(failResults[0].status, 'rejected')
  assert.equal(failResults[1].status, 'rejected')

  // 2. Immediate retry after failure succeeds and concurrent retry calls are single-flight.
  const ok1 = webMod.init({ module_or_path: validBytes })
  const ok2 = webMod.init({ module_or_path: validBytes })
  assert.strictEqual(ok1, ok2, 'concurrent retry init() calls must share one Promise')

  const [exp1, exp2] = await Promise.all([ok1, ok2])
  assert.strictEqual(exp1, exp2)
  assert.strictEqual(exp1.memory, exp2.memory)

  // 3. Allocate a live LunaVDB handle in linear memory, then call init() again —
  //    must NOT re-instantiate or overwrite linear memory.
  const db = new webMod.LunaVDB({ distance: 'cosine' })
  db.upsert({ embeddings: [{ id: 'alive', embeddings: [1, 0, 0, 0] }] })

  const exp3 = await webMod.init({ module_or_path: validBytes })
  assert.strictEqual(exp3.memory, exp1.memory, 'subsequent init() must keep the same Wasm memory')
  assert.equal(db.size(), 1)
  assert.equal(db.search([1, 0, 0, 0], 1).neighbors[0].id, 'alive')
  db.free()
})

// ---------------------------------------------------------------------------
// (c) Non-blocking Worker test with 4,096 x 384 vectors & dispose / recycle
// ---------------------------------------------------------------------------

await test('(c) non-blocking Worker with 4,096 x 384 vectors keeps main-thread event-loop lag low and disposes cleanly', async () => {
  const { createLunaStore, createLunaWorker } = await import('@chatluna/luna-vdb')

  await withTempDir(async (dir) => {
    const N = 4096
    const DIM = 384
    const items = new Array(N)
    for (let i = 0; i < N; i += 1) {
      items[i] = {
        id: `doc-${i}`,
        embedding: makeVector(i + 1, DIM),
        payload: { idx: i, group: i % 16 },
      }
    }

    const store = createLunaStore({
      dir,
      metric: 'cosine',
      worker: true,
    })

    // Measure main-thread event loop lag during heavy 4096 x 384 upsert + IVF train + persist + search.
    const h = monitorEventLoopDelay({ resolution: 10 })
    let ticks = 0
    let maxTickGapMs = 0
    let lastTick = performance.now()
    const timer = setInterval(() => {
      const now = performance.now()
      const gap = now - lastTick
      if (gap > maxTickGapMs) maxTickGapMs = gap
      lastTick = now
      ticks += 1
    }, 10)

    h.enable()
    try {
      await store.upsert('bench-ns', items)
      const hits = await store.search('bench-ns', items[1234].embedding, { topK: 5 })
      assert.equal(hits[0].id, 'doc-1234')
      assert.ok(hits[0].score < 1e-4)
      assert.deepEqual(hits[0].payload, { idx: 1234, group: 1234 % 16 })
    } finally {
      clearInterval(timer)
      h.disable()
    }

    const p99Ms = h.percentile(99) / 1e6
    const maxMs = h.max / 1e6
    console.log(
      `       4096x384 worker event-loop lag: p99=${p99Ms.toFixed(1)}ms max=${maxMs.toFixed(1)}ms maxIntervalGap=${maxTickGapMs.toFixed(1)}ms ticks=${ticks}`,
    )
    // Verify the main thread kept ticking freely instead of stalling for hundreds of ms.
    assert.ok(ticks >= 3, `expected main-thread timer to tick during worker work, got ${ticks} ticks`)
    assert.ok(
      p99Ms < 100,
      `expected low main-thread p99 event-loop delay (<100ms), got ${p99Ms.toFixed(1)}ms`,
    )

    assert.equal(store.isWorkerActive, true)
    await store.dispose()
    assert.equal(store.isWorkerActive, false)
    assert.equal(store.isDisposed, true)
    // Idempotent close/dispose.
    await store.close()
    await assert.rejects(() => store.count('bench-ns'), /disposed/)
  })

  // Also test idleTimeoutMs worker recycle on LunaWorker.
  const worker = createLunaWorker({ distance: 'cosine', idleTimeoutMs: 60 })
  try {
    await worker.upsert({ embeddings: [{ id: 'k1', embeddings: [1, 0, 0] }] })
    assert.equal(worker.isWorkerActive, true)

    // Wait for idle recycle to terminate the worker.
    await new Promise((r) => setTimeout(r, 150))
    assert.equal(worker.isWorkerActive, false, 'worker should terminate after idleTimeoutMs')

    // Next call transparently respawns worker and restores state.
    const res = await worker.search([1, 0, 0], 1)
    assert.equal(worker.isWorkerActive, true)
    assert.equal(res.neighbors[0].id, 'k1')
  } finally {
    await worker.close()
    assert.equal(worker.isWorkerActive, false)
  }
})

// ---------------------------------------------------------------------------
// (d) Engine semantics & distance contract
// ---------------------------------------------------------------------------

await test('(d) engine semantics: replacing upsert, idempotent remove, atomic batch rejection, strict query, cosine [0, 2]', async () => {
  const { LunaVDB } = await import('@chatluna/luna-vdb')
  const db = new LunaVDB({ distance: 'cosine' })

  try {
    // 1. Replacing upsert + intra-batch last-write-wins.
    db.upsert({
      embeddings: [
        { id: 'a', embeddings: [1, 0, 0] },
        { id: 'b', embeddings: [0, 1, 0] },
        { id: 'a', embeddings: [0, 0, 5] }, // overwrites 'a' within same batch
      ],
    })
    assert.equal(db.size(), 2)
    assert.equal(db.search([0, 0, 1], 1).neighbors[0].id, 'a')

    // Overwrite existing 'b' cleanly.
    db.upsert({ embeddings: [{ id: 'b', embeddings: [-10, 0, 0] }] })
    assert.equal(db.size(), 2)
    assert.equal(db.search([-1, 0, 0], 1).neighbors[0].id, 'b')

    // 2. Atomic batch rejection: bad dim, empty vector, NaN, Infinity -> zero partial writes.
    assert.throws(
      () =>
        db.upsert({
          embeddings: [
            { id: 'good', embeddings: [1, 1, 0] },
            { id: 'bad-dim', embeddings: [1, 2] },
          ],
        }),
      /dimension mismatch/,
    )
    assert.equal(db.has('good'), false)
    assert.equal(db.size(), 2)

    assert.throws(
      () =>
        db.upsert({
          embeddings: [
            { id: 'good', embeddings: [1, 1, 0] },
            { id: 'empty', embeddings: [] },
          ],
        }),
      /empty/,
    )
    assert.equal(db.has('good'), false)

    assert.throws(
      () =>
        db.upsert({
          embeddings: [
            { id: 'good', embeddings: [1, 1, 0] },
            { id: 'nan', embeddings: [NaN, 0, 0] },
          ],
        }),
      /non-finite/,
    )
    assert.equal(db.has('good'), false)

    assert.throws(
      () =>
        db.upsert({
          embeddings: [
            { id: 'good', embeddings: [1, 1, 0] },
            { id: 'inf', embeddings: [Infinity, 0, 0] },
          ],
        }),
      /non-finite/,
    )
    assert.equal(db.has('good'), false)

    // 3. Strict query validation: dimension mismatch, empty, NaN/Inf.
    assert.throws(() => db.search([1, 0], 1), /dimension mismatch/)
    assert.throws(() => db.search([1, 0, 0, 0], 1), /dimension mismatch/)
    assert.throws(() => db.search([], 1), /empty/)
    assert.throws(() => db.search([NaN, 0, 0], 1), /non-finite/)
    assert.throws(() => db.searchExact([1, 0], 1), /dimension mismatch/)
    assert.throws(() => db.searchExact([Infinity, 0, 0], 1), /non-finite/)

    // 4. Cosine distance contract: 1 - cos(u, v) in [0, 2] for normalized, unnormalized, zero vectors.
    db.clear()
    db.upsert({
      embeddings: [
        { id: 'unit-pos', embeddings: [0.6, 0.8] },
        { id: 'unnorm-pos', embeddings: [30, 40] }, // same direction as [0.6, 0.8]
        { id: 'orth', embeddings: [-4, 3] }, // orthogonal
        { id: 'opp', embeddings: [-6, -8] }, // opposite
        { id: 'zero', embeddings: [0, 0] }, // zero-norm
      ],
    })
    const res = db.search([6, 8], 5)
    const byId = new Map(res.neighbors.map((n) => [n.id, n.distance]))
    assert.ok(byId.get('unit-pos') >= 0 && byId.get('unit-pos') < 1e-5)
    assert.ok(byId.get('unnorm-pos') >= 0 && byId.get('unnorm-pos') < 1e-5)
    assert.ok(Math.abs(byId.get('orth') - 1.0) < 1e-5)
    assert.ok(Math.abs(byId.get('zero') - 1.0) < 1e-5)
    assert.ok(Math.abs(byId.get('opp') - 2.0) < 1e-5)
    for (const d of byId.values()) {
      assert.ok(d >= 0 && d <= 2, `cosine distance ${d} out of [0, 2]`)
    }

    // Zero query also returns deterministic distance 1.0 in [0, 2].
    const zeroRes = db.search([0, 0], 5)
    for (const n of zeroRes.neighbors) {
      assert.ok(Math.abs(n.distance - 1.0) < 1e-5)
    }

    // 5. Snapshot records and validates metric & dimension metadata.
    const snap = db.serialize()
    assert.throws(
      () => LunaVDB.deserialize(snap, { distance: 'euclidean' }),
      /distance mismatch/,
    )
    const restored = LunaVDB.deserialize(snap, { distance: 'cosine' })
    assert.equal(restored.distance(), 'cosine')
    assert.equal(restored.dimension(), 2)
    restored.free()

    // 6. Idempotent remove.
    db.remove(['missing-1', 'orth', 'missing-2', 'orth'])
    assert.equal(db.size(), 4)
    assert.equal(db.has('orth'), false)
  } finally {
    db.free()
  }
})

// ---------------------------------------------------------------------------
// (e) Persistent LunaStore: restart recovery, lossless namespaces, filter recall, integrity
// ---------------------------------------------------------------------------

await test('(e) LunaStore restart recovery without prior upsert & lossless kb:a vs kb_a isolation', async () => {
  const { createLunaStore } = await import('@chatluna/luna-vdb/store')

  await withTempDir(async (dir) => {
    const store1 = createLunaStore({ dir })
    assert.equal(store1.metric, 'cosine')

    // Tricky namespaces that would collide under naive filename sanitization.
    const trickyNamespaces = ['kb:a', 'kb_a', 'kb/a', 'kb..a', '知识库:测试']
    for (let idx = 0; idx < trickyNamespaces.length; idx += 1) {
      const ns = trickyNamespaces[idx]
      const vec = [0, 0, 0, 0, 0]
      vec[idx] = 1
      await store1.upsert(ns, [
        { id: 'doc-1', embedding: vec, payload: { ns, idx, nested: { ok: true } } },
        { id: 'doc-2', embedding: [1, 1, 1, 1, 1], payload: { ns, second: true } },
      ])
    }

    const nsList1 = (await store1.namespaces()).sort()
    assert.deepEqual(nsList1, [...trickyNamespaces].sort())
    await store1.dispose()

    // Fresh LunaStore on the same dir: immediately call namespaces / search / remove / clear WITHOUT upsert!
    const store2 = createLunaStore({ dir })
    try {
      assert.deepEqual((await store2.listNamespaces()).sort(), [...trickyNamespaces].sort())

      // Verify exact isolation between kb:a and kb_a.
      const hitColon = await store2.search('kb:a', [1, 0, 0, 0, 0], { topK: 1 })
      assert.equal(hitColon.length, 1)
      assert.equal(hitColon[0].id, 'doc-1')
      assert.deepEqual(hitColon[0].payload, { ns: 'kb:a', idx: 0, nested: { ok: true } })

      const hitUnderscore = await store2.search('kb_a', [0, 1, 0, 0, 0], { topK: 1 })
      assert.equal(hitUnderscore.length, 1)
      assert.equal(hitUnderscore[0].id, 'doc-1')
      assert.deepEqual(hitUnderscore[0].payload, { ns: 'kb_a', idx: 1, nested: { ok: true } })

      // Immediate remove without prior upsert.
      await store2.remove('kb:a', ['doc-1', 'nonexistent'])
      assert.equal(await store2.count('kb:a'), 1)
      assert.equal(await store2.count('kb_a'), 2)

      // Immediate clear without prior upsert.
      await store2.clear('kb/a')
      assert.equal(await store2.count('kb/a'), 0)
      assert.deepEqual(await store2.search('kb/a', [0, 0, 1, 0, 0]), [])
    } finally {
      await store2.dispose()
    }

    // Reopen a third time to verify remove & clear persisted atomically.
    const store3 = createLunaStore({ dir })
    try {
      assert.equal(await store3.count('kb:a'), 1)
      assert.equal(await store3.count('kb/a'), 0)
      assert.equal(await store3.count('kb_a'), 2)
      const remaining = await store3.search('kb:a', [1, 1, 1, 1, 1], { topK: 5 })
      assert.equal(remaining.length, 1)
      assert.equal(remaining[0].id, 'doc-2')
    } finally {
      await store3.dispose()
    }
  })
})

await test('(e) LunaStore high-selectivity filter recall, pagination, and idle worker recycle', async () => {
  const { createLunaStore } = await import('@chatluna/luna-vdb')

  await withTempDir(async (dir) => {
    const store = createLunaStore({
      dir,
      metric: 'cosine',
      idleTimeoutMs: 60,
      indexOptions: { ivfThreshold: 256 },
    })

    try {
      const total = 1500
      const dim = 32
      const query = makeVector(999_999, dim)
      const items = []
      // Only 6 out of 1500 items (0.4% selectivity) have tag === 'rare'.
      const rareIds = new Set(['v-17', 'v-311', 'v-709', 'v-1001', 'v-1234', 'v-1499'])
      for (let i = 0; i < total; i += 1) {
        const id = `v-${i}`
        items.push({
          id,
          embedding: makeVector(i + 1, dim),
          payload: { tag: rareIds.has(id) ? 'rare' : 'common', i },
        })
      }
      await store.upsert('filtered', items)

      // Wait for idle worker recycle, then run filtered search to verify transparent reload.
      await new Promise((r) => setTimeout(r, 150))
      assert.equal(store.isWorkerActive, false, 'store worker should recycle while idle')

      const allRare = await store.search('filtered', query, {
        topK: 6,
        filter: (payload) => payload && payload.tag === 'rare',
      })
      assert.equal(allRare.length, 6, 'high-selectivity filter must recover all 6 rare items')
      assert.deepEqual(new Set(allRare.map((h) => h.id)), rareIds)

      // Verify ascending cosine distances and pagination with offset.
      for (let i = 1; i < allRare.length; i += 1) {
        assert.ok(allRare[i - 1].score <= allRare[i].score + 1e-6)
      }
      const page2 = await store.search('filtered', query, {
        topK: 2,
        offset: 2,
        filter: (payload) => payload && payload.tag === 'rare',
      })
      assert.deepEqual(
        page2.map((h) => h.id),
        allRare.slice(2, 4).map((h) => h.id),
      )

      // Atomic batch rejection in LunaStore leaves disk & memory untouched.
      await assert.rejects(
        () =>
          store.upsert('filtered', [
            { id: 'bad-batch-good-item', embedding: makeVector(777, dim), payload: { x: 1 } },
            { id: 'bad-batch-nan', embedding: [NaN, ...new Array(dim - 1).fill(0)] },
          ]),
        /non-finite/,
      )
      assert.equal(await store.count('filtered'), total)

      // Strict query dimension mismatch in LunaStore.
      await assert.rejects(() => store.search('filtered', [1, 2, 3]), /dimension mismatch/)
    } finally {
      await store.dispose()
    }
  })
})

await test('(e) LunaStore CRC-32 corruption detection & metric mismatch guard', async () => {
  const { createLunaStore } = await import('@chatluna/luna-vdb')

  await withTempDir(async (dir) => {
    const store = createLunaStore({ dir, metric: 'cosine' })
    await store.upsert('ns1', [{ id: 'a', embedding: [1, 0, 0], payload: { ok: true } }])
    await store.dispose()

    // 1. Metric mismatch on reopen throws clearly.
    const wrongMetric = createLunaStore({ dir, metric: 'euclidean' })
    try {
      await assert.rejects(() => wrongMetric.namespaces(), /metric mismatch/)
    } finally {
      await wrongMetric.dispose()
    }

    // 2. Verify new namespaces store payloads inside unified v3 .lvdb (no .payloads.json sidecar),
    //    and flipping a byte in .lvdb catches payload/vector corruption via LVD3 CRC-32!
    const nsDir = path.join(dir, 'namespaces')
    const files = await fs.readdir(nsDir)
    assert.equal(
      files.find((f) => f.endsWith('.payloads.json')),
      undefined,
      'new namespaces must embed payloads in v3 .lvdb without writing .payloads.json',
    )
    const snapshotFile = path.join(nsDir, files.find((f) => f.endsWith('.lvdb')))
    const catalogFile = path.join(dir, 'catalog.json')

    const origSnap = await fs.readFile(snapshotFile)
    const badSnap = Buffer.from(origSnap)
    badSnap[badSnap.length - 1] ^= 0xff
    await fs.writeFile(snapshotFile, badSnap)
    const sSnap = createLunaStore({ dir })
    try {
      await assert.rejects(() => sSnap.search('ns1', [1, 0, 0]), /checksum mismatch|corrupt/)
    } finally {
      await sSnap.dispose()
      await fs.writeFile(snapshotFile, origSnap)
    }

    // 3. Flip a byte in catalog.json -> CRC-32 catches it!
    const origCatalog = await fs.readFile(catalogFile)
    const badCatalog = Buffer.from(origCatalog.toString('utf8').replace('ns1', 'ns2'), 'utf8')
    await fs.writeFile(catalogFile, badCatalog)
    const sCat = createLunaStore({ dir })
    try {
      await assert.rejects(() => sCat.namespaces(), /checksum mismatch/)
    } finally {
      await sCat.dispose()
      await fs.writeFile(catalogFile, origCatalog)
    }
  })
})

// ---------------------------------------------------------------------------
// (f) Iteration 3: Structured filter pushdown, cold/live stats, legacy migration, RaBitQ4
// ---------------------------------------------------------------------------

await test('(f) structured metadata filter pushdown (2% selectivity), dot-paths, and invalid operator rejection', async () => {
  const { createLunaStore, LunaVDB } = await import('@chatluna/luna-vdb')

  // Direct LunaVDB structured filter + enriched stats + TypeError on invalid $op
  const db = new LunaVDB({ distance: 'cosine', ivfThreshold: 256 })
  try {
    db.upsert({
      embeddings: [
        { id: 'a', embeddings: [1, 0, 0, 0], payload: { kbId: 'kb-1', score: 10, tags: ['rust', 'wasm'], meta: { folder: 'docs' } } },
        { id: 'b', embeddings: [0.9, 0.1, 0, 0], payload: { kbId: 'kb-1', score: 25, status: null, tags: ['js'] } },
        { id: 'c', embeddings: [0, 1, 0, 0], payload: { kbId: 'kb-2', score: 30, status: 'archived' } },
        { id: 'd', embeddings: [0, 0, 1, 0] },
      ],
    })
    assert.deepEqual(db.getPayload('a'), { kbId: 'kb-1', score: 10, tags: ['rust', 'wasm'], meta: { folder: 'docs' } })
    assert.equal(db.getPayload('d'), undefined)

    const res = db.search([1, 0, 0, 0], 5, {
      filter: { 'meta.folder': 'docs', tags: { $contains: 'wasm' }, score: { $gte: 10 } },
      includePayload: true,
    })
    assert.equal(res.totalMatched, 1)
    assert.equal(res.neighbors.length, 1)
    assert.equal(res.neighbors[0].id, 'a')
    assert.deepEqual(res.neighbors[0].payload, { kbId: 'kb-1', score: 10, tags: ['rust', 'wasm'], meta: { folder: 'docs' } })

    // Strict Missing vs null
    const nullOnly = db.search([1, 0, 0, 0], 5, { filter: { status: null } })
    assert.deepEqual(nullOnly.neighbors.map((n) => n.id), ['b'])
    const existsTrue = db.search([1, 0, 0, 0], 5, { filter: { status: { $exists: true } } })
    assert.deepEqual(new Set(existsTrue.neighbors.map((n) => n.id)), new Set(['b', 'c']))

    // Unknown $ operator throws TypeError without locking the handle
    assert.throws(() => db.search([1, 0, 0, 0], 5, { filter: { $regex: '.*' } }), TypeError)
    assert.throws(() => db.search([1, 0, 0, 0], 5, { filter: { kbId: { $unknownOp: 1 } } }), TypeError)
    assert.equal(db.size(), 4)

    const stats = db.stats()
    assert.equal(stats.exact, true)
    assert.equal(stats.payloadCount, 3)
    assert.ok(stats.metadataBytes > 0)
    assert.ok(stats.indexedFields >= 3)
  } finally {
    db.free()
  }

  // LunaStore pushdown structured filter at 2% selectivity vs JS callback filter
  await withTempDir(async (dir) => {
    const store = createLunaStore({
      dir,
      metric: 'cosine',
      indexOptions: { ivfThreshold: 256 },
    })
    try {
      const N = 1500
      const dim = 32
      const items = []
      for (let i = 0; i < N; i += 1) {
        items.push({
          id: `item-${i}`,
          embedding: makeVector(i + 100, dim),
          payload: {
            kbId: i % 50 === 0 ? 'rare-kb' : `kb-${i % 10}`, // 2% selectivity = 30 items
            score: i,
            tags: i % 50 === 0 ? ['target', 'alpha'] : ['common'],
            nested: { tier: i % 2 === 0 ? 'pro' : 'free' },
          },
        })
      }
      await store.upsert('pushdown-ns', items)

      const q = makeVector(777_777, dim)
      const structuredHits = await store.search('pushdown-ns', q, {
        topK: 10,
        filter: { kbId: 'rare-kb', tags: { $contains: 'target' }, 'nested.tier': 'pro' },
      })
      const callbackHits = await store.search('pushdown-ns', q, {
        topK: 10,
        exact: true,
        filter: (p) => p && p.kbId === 'rare-kb' && Array.isArray(p.tags) && p.tags.includes('target') && p.nested?.tier === 'pro',
      })
      assert.equal(structuredHits.length, 10)
      assert.deepEqual(
        structuredHits.map((h) => h.id),
        callbackHits.map((h) => h.id),
        '2% selectivity pushdown filter must match exact ground truth 100%',
      )

      // Pagination via offset works on pushdown filter
      const page2 = await store.search('pushdown-ns', q, {
        topK: 3,
        offset: 3,
        filter: { kbId: 'rare-kb', tags: { $contains: 'target' }, 'nested.tier': 'pro' },
      })
      assert.deepEqual(
        page2.map((h) => h.id),
        structuredHits.slice(3, 6).map((h) => h.id),
      )

      // Invalid structured filter rejects with TypeError
      await assert.rejects(
        () => store.search('pushdown-ns', q, { filter: { kbId: { $badOp: 'x' } } }),
        TypeError,
      )
    } finally {
      await store.dispose()
    }
  })
})

await test('(f) LunaStore zero-wakeup cold stats, live stats, and missing namespace stats', async () => {
  const { createLunaStore } = await import('@chatluna/luna-vdb')

  await withTempDir(async (dir) => {
    const writer = createLunaStore({
      dir,
      metric: 'cosine',
      quantization: 'rabitq4',
      indexOptions: { ivfThreshold: 256 },
    })
    const dim = 64
    const items = Array.from({ length: 400 }, (_, i) => ({
      id: `r-${i}`,
      embedding: makeVector(i + 1, dim),
      payload: { idx: i, tag: i % 5 === 0 ? 'hit' : 'miss' },
    }))
    await writer.upsert('quant-ns', items)
    await writer.dispose()

    // Fresh store: Worker is NOT active yet!
    const reader = createLunaStore({
      dir,
      metric: 'cosine',
      quantization: 'rabitq4',
      indexOptions: { ivfThreshold: 256 },
    })
    try {
      assert.equal(reader.isWorkerActive, false)

      // Missing namespace
      const missing = await reader.stats('does-not-exist')
      assert.equal(missing.exists, false)
      assert.equal(missing.count, 0)
      assert.equal(missing.exact, true)
      assert.equal(missing.indexed, false)
      assert.equal(missing.bytes, 0)
      assert.equal(missing.loaded, false)
      assert.equal(reader.isWorkerActive, false, 'missing stats must not wake Worker')

      // Cold namespace stats MUST NOT wake the Worker!
      const t0 = performance.now()
      const cold = await reader.stats('quant-ns')
      const elapsedMs = performance.now() - t0
      assert.equal(reader.isWorkerActive, false, 'cold stats() must NOT wake Worker or deserialize .lvdb')
      assert.equal(cold.exists, true)
      assert.equal(cold.loaded, false)
      assert.equal(cold.count, 400)
      assert.equal(cold.dimension, dim)
      assert.equal(cold.metric, 'cosine')
      assert.equal(cold.indexed, true)
      assert.equal(cold.exact, false)
      assert.equal(cold.quantization, 'rabitq4')
      assert.ok(cold.bytes > 0)
      assert.equal(cold.memoryBytes, undefined)
      console.log(`       cold stats() answered in ${elapsedMs.toFixed(2)}ms with workerActive=false`)

      // Live stats wakes Worker and merges live WASM diagnostics
      const live = await reader.stats('quant-ns', { live: true })
      assert.equal(reader.isWorkerActive, true)
      assert.equal(live.exists, true)
      assert.equal(live.loaded, true)
      assert.equal(live.count, 400)
      assert.equal(live.quantization, 'rabitq4')
      assert.equal(live.payloadCount, 400)
      assert.ok(live.memoryBytes > 0)
      assert.ok(live.metadataBytes > 0)
      assert.ok(live.nlist > 0)
      assert.ok(typeof live.simd === 'string' && live.simd.length > 0)

      // Structured filtered search works on RaBitQ4 persisted namespace too!
      const hits = await reader.search('quant-ns', makeVector(1, dim), {
        topK: 5,
        filter: { tag: 'hit' },
      })
      assert.equal(hits.length, 5)
      for (const hit of hits) {
        assert.equal(hit.payload.tag, 'hit')
      }
    } finally {
      await reader.dispose()
    }
  })
})

await test('(f) transparent zero-downtime legacy v2 + .payloads.json migration & CRC-32 validation', async () => {
  const crypto = await import('node:crypto')
  const { createLunaStore, LunaVDB, snapshotVersion } = await import('@chatluna/luna-vdb')
  const { crc32Hex } = require(path.join(repoRoot, 'pkg', 'crc32.cjs'))

  const encodeLegacyEnvelope = (obj) => {
    const body = JSON.stringify(obj)
    const crc32 = crc32Hex(Buffer.from(body, 'utf8'))
    return Buffer.from(JSON.stringify({ version: 1, crc32, body }), 'utf8')
  }

  await withTempDir(async (dir) => {
    const ns = 'legacy-kb'
    const fileId = crypto.createHash('sha256').update(ns, 'utf8').digest('hex')
    const nsDir = path.join(dir, 'namespaces')
    await fs.mkdir(nsDir, { recursive: true })

    // Create a genuine v2 snapshot (no embedded payloads) + legacy .payloads.json + v1 catalog.json.
    const db = new LunaVDB({ distance: 'cosine' })
    db.upsert({
      embeddings: [
        { id: 'old-1', embeddings: [1, 0, 0, 0] },
        { id: 'old-2', embeddings: [0, 1, 0, 0] },
      ],
    })
    const v2Snap = db.serialize(true)
    db.free()
    assert.equal(snapshotVersion(v2Snap), 2)

    const snapPath = path.join(nsDir, `${fileId}.lvdb`)
    const payloadsPath = path.join(nsDir, `${fileId}.payloads.json`)
    const catalogPath = path.join(dir, 'catalog.json')

    const origPayloadsBytes = encodeLegacyEnvelope({
      'old-1': { source: 'legacy', rank: 1 },
      'old-2': { source: 'legacy', rank: 2 },
    })
    await fs.writeFile(snapPath, v2Snap)
    await fs.writeFile(payloadsPath, origPayloadsBytes)
    await fs.writeFile(
      catalogPath,
      encodeLegacyEnvelope({
        version: 1,
        metric: 'cosine',
        namespaces: {
          [ns]: { fileId, metric: 'cosine', dimension: 4, count: 2, updatedAt: 1700000000000 },
        },
      }),
    )

    // 1. Corrupt legacy .payloads.json -> CRC-32 still catches it cleanly!
    const tampered = Buffer.from(origPayloadsBytes.toString('utf8').replace('legacy', 'broken'), 'utf8')
    await fs.writeFile(payloadsPath, tampered)
    const badStore = createLunaStore({ dir })
    try {
      await assert.rejects(() => badStore.search(ns, [1, 0, 0, 0]), /checksum mismatch/)
    } finally {
      await badStore.dispose()
      await fs.writeFile(payloadsPath, origPayloadsBytes)
    }

    // 2. Load legacy store -> payloads injected into Rust, pushdown filter works immediately!
    const store = createLunaStore({ dir })
    try {
      const hits = await store.search(ns, [1, 0, 0, 0], {
        topK: 5,
        filter: { source: 'legacy', rank: { $gte: 2 } },
      })
      assert.equal(hits.length, 1)
      assert.equal(hits[0].id, 'old-2')
      assert.deepEqual(hits[0].payload, { source: 'legacy', rank: 2 })

      // 3. Next write upgrades snapshot to unified v3 .lvdb and removes legacy .payloads.json!
      await store.upsert(ns, [
        { id: 'new-3', embedding: [0, 0, 1, 0], payload: { source: 'v3', rank: 3 } },
      ])
    } finally {
      await store.dispose()
    }

    const migratedSnap = await fs.readFile(snapPath)
    assert.equal(snapshotVersion(migratedSnap), 3, 'migrated snapshot must be LVD3 v3')
    await assert.rejects(() => fs.stat(payloadsPath), /ENOENT/)

    // 4. Reopen after migration: both old and new payloads survive in unified v3 .lvdb!
    const reopened = createLunaStore({ dir })
    try {
      const all = await reopened.search(ns, [1, 0, 0, 0], { topK: 5 })
      const byId = new Map(all.map((h) => [h.id, h.payload]))
      assert.deepEqual(byId.get('old-1'), { source: 'legacy', rank: 1 })
      assert.deepEqual(byId.get('old-2'), { source: 'legacy', rank: 2 })
      assert.deepEqual(byId.get('new-3'), { source: 'v3', rank: 3 })
    } finally {
      await reopened.dispose()
    }
  })
})

// ---------------------------------------------------------------------------
// (g) Iteration 4: Persistent Fulltext Store (LFS1 + WAL + Compaction) & Hybrid
// ---------------------------------------------------------------------------

await test('(g) LunaFulltext standalone + LunaPagedSegment + createLunaFulltextStore (boost, loose, filter, WAL crash recovery, flush & K-way compaction)', async () => {
  const crypto = await import('node:crypto')
  const {
    LunaFulltext,
    LunaPagedSegment,
    createLunaFulltextStore,
    fuseRankings,
    tokenizeText,
  } = await import('@chatluna/luna-vdb')

  // 1. Direct tokenizer & LunaFulltext serialize/deserialize roundtrip
  assert.deepEqual(tokenizeText('camelCase_v2 全文搜索'), ['camel', 'case', 'v2', '全文', '文搜', '搜索'])
  const ft = new LunaFulltext()
  try {
    ft.upsert([
      { id: 'a', fields: { title: 'Rust Engine', body: 'fast wasm fulltext search' }, payload: { lang: 'en', score: 10 } },
      { id: 'b', fields: { title: '中文引擎', body: '持久化全文检索与分段合并' }, payload: { lang: 'zh', score: 20 } },
    ])
    assert.equal(ft.len(), 2)
    const snap = ft.serialize()
    const ft2 = LunaFulltext.deserialize(snap)
    try {
      assert.equal(ft2.len(), 2)
      const zhHits = ft2.search('全文检索', { includePayload: true })
      assert.equal(zhHits.length, 1)
      assert.equal(zhHits[0].id, 'b')
      assert.deepEqual(zhHits[0].payload, { lang: 'zh', score: 20 })
    } finally {
      ft2.free()
    }

    // LunaPagedSegment.fromBytes works in browser / in-memory mode too!
    const seg = LunaPagedSegment.fromBytes(snap)
    try {
      assert.equal(seg.docCount(), 2)
      assert.equal(seg.findDocId('b'), 1)
      assert.equal(seg.findDocId('missing'), undefined)
      const hits = seg.search('wasm', { includePayload: true })
      assert.equal(hits.length, 1)
      assert.equal(hits[0].id, 'a')
    } finally {
      seg.free()
    }
  } finally {
    ft.free()
  }

  // 2. Persistent createLunaFulltextStore: WAL, boost, loose, structured & callback filters,
  //    cold stats without Worker wakeup, crash-safe partial WAL tail, flush & K-way merge!
  await withTempDir(async (dir) => {
    const store = createLunaFulltextStore({
      dir,
      flushThreshold: 10,
      mergeSegmentThreshold: 3,
      tombstoneRatioThreshold: 0.3,
    })
    assert.equal(store.name, 'luna-vdb')
    assert.equal(store.mode, 'fulltext')

    try {
      // Batch 1 (5 docs — stays in WAL + MemSegment)
      await store.upsert('kb/notes', [
        {
          id: 'doc-1',
          fields: { title: 'javascript compiler architecture', body: 'general web notes' },
          payload: { kb: 'kb-1', status: 'active', tags: ['js', 'compiler'] },
        },
        {
          id: 'doc-2',
          fields: { title: 'general notes', body: 'javascript compiler compiler guide' },
          payload: { kb: 'kb-1', status: 'active', tags: ['js'] },
        },
        {
          id: 'doc-3',
          fields: { title: 'javascripting plugins', body: 'compaction and segment merge' },
          payload: { kb: 'kb-2', status: 'archived', tags: ['plugin'] },
        },
        {
          id: 'doc-4',
          fields: { title: '持久化全文搜索', body: '向量数据库混合检索与分页' },
          payload: { kb: 'kb-1', status: 'active', tags: ['zh'] },
        },
        {
          id: 'doc-5',
          tokens: { content: ['custom_intl_tok', 'exact_only'] },
          payload: { kb: 'kb-2', status: 'active', tags: ['pretok'] },
        },
      ])

      // Dynamic field boost flips ranking!
      const titleBoostHits = await store.search('kb/notes', 'javascript', {
        boost: { title: 5, body: 1 },
      })
      assert.equal(titleBoostHits[0].id, 'doc-1')

      const bodyBoostHits = await store.search('kb/notes', 'javascript', {
        boost: { title: 0.2, body: 5 },
      })
      assert.equal(bodyBoostHits[0].id, 'doc-2')

      // Loose prefix (`len >= 3`) + 1-edit typo (`len >= 5`)
      const prefixHits = await store.search('kb/notes', 'javascr', { loose: true })
      assert.ok(prefixHits.some((h) => h.id === 'doc-3'))

      const typoHits = await store.search('kb/notes', 'compation', { loose: true })
      assert.equal(typoHits.length, 1)
      assert.equal(typoHits[0].id, 'doc-3')

      // Structured #1135 filter AND JS callback filter
      const structHits = await store.search('kb/notes', 'javascript', {
        filter: { kb: 'kb-1', tags: { $contains: 'compiler' } },
      })
      assert.equal(structHits.length, 1)
      assert.equal(structHits[0].id, 'doc-1')
      assert.deepEqual(structHits[0].payload.tags, ['js', 'compiler'])

      const cbHits = await store.search('kb/notes', 'javascript', {
        filter: (p) => p && p.tags && p.tags.includes('compiler'),
      })
      assert.deepEqual(cbHits.map((h) => h.id), ['doc-1'])

      // Pre-tokenized query matches pre-tokenized document!
      const preTokHits = await store.search('kb/notes', '', {
        queryTokens: ['custom_intl_tok'],
      })
      assert.equal(preTokHits.length, 1)
      assert.equal(preTokHits[0].id, 'doc-5')

      // Trigger multiple segment flushes (>= 10 docs each) + K-way compaction (> 3 segments)!
      for (let batch = 0; batch < 4; batch += 1) {
        const batchDocs = Array.from({ length: 12 }, (_, j) => ({
          id: `bulk-${batch}-${j}`,
          fields: {
            title: `segment batch ${batch} item ${j}`,
            body: `persistent fulltext index chunk ${batch * 12 + j} 搜索测试`,
          },
          payload: { kb: batch % 2 === 0 ? 'kb-even' : 'kb-odd', batch },
        }))
        await store.upsert('kb/notes', batchDocs)
      }

      const afterCompaction = await store.stats('kb/notes', { live: true })
      assert.equal(afterCompaction.count, 5 + 48)
      assert.ok(afterCompaction.segments <= 3, `expected K-way compaction to keep segments <= 3, got ${afterCompaction.segments}`)

      // Remove a doc & update another doc in immutable segments (creates tombstones + WAL)
      await store.remove('kb/notes', ['doc-2', 'bulk-0-0'])
      await store.upsert('kb/notes', [
        {
          id: 'doc-4',
          fields: { title: '持久化全文搜索更新版', body: 'updated version two' },
          payload: { kb: 'kb-1', status: 'updated' },
        },
      ])
    } finally {
      await store.dispose()
    }

    // Simulate a crash mid-WAL write by appending truncated garbage bytes to wal.log!
    const fileId = crypto.createHash('sha256').update('kb/notes', 'utf8').digest('hex')
    const walPath = path.join(dir, 'namespaces', fileId, 'wal.log')
    await fs.appendFile(walPath, Buffer.from([0x4c, 0x57, 0xff, 0x00, 0x00, 0x00, 0x12, 0x34]))

    // Reopen fresh store: verify cold stats (<1ms, Worker NOT active!) AND crash-safe WAL replay!
    const reopened = createLunaFulltextStore({ dir })
    try {
      assert.equal(reopened.isWorkerActive, false)
      const cold = await reopened.stats('kb/notes')
      assert.equal(reopened.isWorkerActive, false, 'cold fulltext stats() must NOT wake Worker')
      assert.equal(cold.exists, true)
      assert.equal(cold.loaded, false)
      assert.equal(cold.count, 51)
      assert.ok(cold.bytes > 0)

      assert.deepEqual(await reopened.listNamespaces(), ['kb/notes'])

      // Search replays WAL (ignoring corrupt tail) and opens paged segments!
      const updated = await reopened.search('kb/notes', '更新版')
      assert.equal(updated.length, 1)
      assert.equal(updated[0].id, 'doc-4')
      assert.equal(updated[0].payload.status, 'updated')

      // Deleted docs never resurface after restart
      const deletedRes = await reopened.search('kb/notes', 'javascript', {
        filter: { kb: 'kb-1' },
      })
      assert.deepEqual(deletedRes.map((h) => h.id), ['doc-1'])

      // Explicit compact() merges all segments + MemSegment cleanly
      await reopened.compact('kb/notes')
      const postCompact = await reopened.stats('kb/notes', { live: true })
      assert.equal(postCompact.segments, 1)
      assert.equal(postCompact.deleted, 0)
      assert.equal(postCompact.count, 51)

      await reopened.clear('kb/notes')
      assert.deepEqual(await reopened.listNamespaces(), [])
      assert.equal((await reopened.stats('kb/notes')).exists, false)
    } finally {
      await reopened.dispose()
    }
  })

  // Direct fuseRankings helper sanity
  const fused = fuseRankings(
    [{ id: 'a', score: 0.1 }, { id: 'b', score: 0.2 }],
    [{ id: 'b', score: 9.0 }, { id: 'c', score: 5.0 }],
    { method: 'rrf', k: 60, topK: 3 },
  )
  assert.equal(fused[0].id, 'b')
  assert.ok(Math.abs(fused[0].vectorScore - 0.2) < 1e-6)
  assert.ok(Math.abs(fused[0].textScore - 9.0) < 1e-6)
})

await test('(g) createLunaStore({ mode: "hybrid" }): upsertHybrid, hybridSearch (RRF + linear + structured filter + restart recovery)', async () => {
  const { createLunaStore } = await import('@chatluna/luna-vdb')

  await withTempDir(async (dir) => {
    const store = createLunaStore({
      dir,
      mode: 'hybrid',
      metric: 'cosine',
      flushThreshold: 100,
    })
    try {
      await store.upsertHybrid('docs', [
        {
          id: 'h-1',
          embedding: [1, 0, 0, 0],
          fields: { title: 'Vector Quantization', body: 'RaBitQ4 and SQ8 compression' },
          payload: { kb: 'kb-a', year: 2026 },
        },
        {
          id: 'h-2',
          embedding: [0.9, 0.1, 0, 0],
          fields: { title: 'BM25F Fulltext Search', body: 'Block-Max WAND and RaBitQ4 hybrid retrieval' },
          payload: { kb: 'kb-a', year: 2026 },
        },
        {
          id: 'h-3',
          embedding: [0, 1, 0, 0],
          fields: { title: 'BM25F Fulltext Engine', body: 'Block-Max WAND paged segments' },
          payload: { kb: 'kb-a', year: 2025 },
        },
        {
          id: 'h-4',
          embedding: [1, 0, 0, 0],
          fields: { title: 'Filtered Out', body: 'Block-Max WAND RaBitQ4' },
          payload: { kb: 'kb-b', year: 2026 },
        },
      ])

      // RRF hybrid search with structured filter excludes h-4 (kb-b) and ranks h-2 #1
      // because h-2 scores high in BOTH vector similarity and text BM25F!
      const rrfHits = await store.hybridSearch('docs', {
        embedding: [1, 0, 0, 0],
        query: 'Block-Max WAND RaBitQ4',
        fusion: 'rrf',
        rrfK: 60,
        filter: { kb: 'kb-a' },
        topK: 3,
      })
      assert.equal(rrfHits.length, 3)
      assert.equal(rrfHits[0].id, 'h-2')
      assert.ok(rrfHits[0].vectorScore !== undefined)
      assert.ok(rrfHits[0].textScore !== undefined)
      assert.deepEqual(rrfHits[0].payload, { kb: 'kb-a', year: 2026 })
      assert.ok(rrfHits.every((h) => h.id !== 'h-4'))

      // Linear fusion with alpha=0.8 favors vector-closest h-1 over text-only h-3
      const linHits = await store.hybridSearch('docs', {
        embedding: [1, 0, 0, 0],
        query: 'BM25F paged segments',
        fusion: 'linear',
        alpha: 0.8,
        filter: { kb: 'kb-a', year: { $gte: 2025 } },
        topK: 3,
      })
      assert.equal(linHits.length, 3)
      assert.ok(linHits[0].score > 0 && linHits[0].score <= 1.0001)

      // Remove h-1 removes from BOTH vector and fulltext sides
      await store.remove('docs', ['h-1'])
    } finally {
      await store.dispose()
    }

    // Reopen fresh hybrid store and verify persistence + deletion across restart!
    const reopened = createLunaStore({ dir, mode: 'hybrid', metric: 'cosine' })
    try {
      const st = await reopened.stats('docs')
      assert.equal(st.exists, true)
      assert.equal(st.count, 3)
      assert.equal(st.fulltext.count, 3)

      const hits = await reopened.hybridSearch('docs', {
        embedding: [1, 0, 0, 0],
        query: 'Block-Max WAND',
        filter: { kb: 'kb-a' },
        topK: 5,
      })
      assert.ok(hits.every((h) => h.id !== 'h-1' && h.id !== 'h-4'))
      assert.equal(hits[0].id, 'h-2')

      await reopened.clear('docs')
      assert.deepEqual(await reopened.listNamespaces(), [])
    } finally {
      await reopened.dispose()
    }
  })
})

console.log(`\n${passed} passed, ${failed} failed`)

if (failed > 0) {
  process.exit(1)
}
