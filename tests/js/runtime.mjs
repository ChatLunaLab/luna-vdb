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

    // 2. Flip a byte in payloads.json -> CRC-32 catches it!
    const nsDir = path.join(dir, 'namespaces')
    const files = await fs.readdir(nsDir)
    const payloadFile = path.join(nsDir, files.find((f) => f.endsWith('.payloads.json')))
    const snapshotFile = path.join(nsDir, files.find((f) => f.endsWith('.lvdb')))
    const catalogFile = path.join(dir, 'catalog.json')

    const origPayload = await fs.readFile(payloadFile)
    const tamperedPayload = Buffer.from(origPayload.toString('utf8').replace('true', 'false'), 'utf8')
    await fs.writeFile(payloadFile, tamperedPayload)
    const sPayload = createLunaStore({ dir })
    try {
      await assert.rejects(() => sPayload.search('ns1', [1, 0, 0]), /checksum mismatch/)
    } finally {
      await sPayload.dispose()
      await fs.writeFile(payloadFile, origPayload)
    }

    // 3. Flip a byte in .lvdb snapshot -> LVD2 CRC-32 catches it!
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

    // 4. Flip a byte in catalog.json -> CRC-32 catches it!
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

console.log(`\n${passed} passed, ${failed} failed`)

if (failed > 0) {
  process.exit(1)
}
