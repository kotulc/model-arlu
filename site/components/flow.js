/**
 * The flow medium in the browser: a port of scripts/flow.py for one run on a grid, with weights trained in
 * Python (site/assets/flow). Two levels: the pixels' nodes, and clusters of 2 x 2 of them running the same
 * model. Each step a node reads the moments of its neighborhood, finds its codes, and decides over a few
 * rounds where its value goes (shares over its edges, or with its cluster) and what it turns into. Arrays are
 * channel-major: index = channel × nodes + node. Checked against Python by scripts/parity.py.
 */
import { scene } from './scenes.js'


export const B = 6  // terms of the edge basis: one constant or "self", then dy, dx, dy², dx², dy dx


// Graphs

/** The n × n grid as a graph: edges to the 3 × 3 neighbors, with positions `pitch` apart. Edges are sorted by
 * their source; `at` holds where each node's edges start, `move` the edge's place in a 3 × 3 square. */
function graph(n, pitch) {
  const N = n * n, at = new Int32Array(N + 1), src = [], dst = [], rel = [], move = []
  for (let j = 0; j < N; j++) {
    for (let e = 0; e < 9; e++) {
      const dy = Math.floor(e / 3) - 1, dx = e % 3 - 1, r = Math.floor(j / n) + dy, c = j % n + dx
      if (r < 0 || r >= n || c < 0 || c >= n) continue
      src.push(j); dst.push(r * n + c); rel.push([dy * pitch, dx * pitch]); move.push(e)
    }
    at[j + 1] = src.length
  }
  const shape = rel.map(([y, x]) => [y, x, y * y, x * x, y * x])
  return { n, N, E: src.length, at, src, dst, rel, move, read: whiten(shape.map(s => [1, ...s])),
    score: whiten(shape.map((s, e) => [src[e] === dst[e] ? 1 : 0, ...s])) }
}


/** Rows of B terms made orthonormal over the edges: phi G^-1/2 with G = phi^T phi / E, flat (E × B). */
function whiten(phi) {
  const G = Array.from({ length: B }, (_, a) => Array.from({ length: B }, (_, b) =>
    phi.reduce((s, p) => s + p[a] * p[b], 0) / phi.length))
  const root = inverse_root(G), out = new Float64Array(phi.length * B)
  phi.forEach((p, e) => {
    for (let b = 0; b < B; b++) for (let a = 0; a < B; a++) out[e * B + b] += p[a] * root[a][b]
  })
  return out
}


/** G^-1/2 of a positive definite matrix by the coupled Newton–Schulz iteration. */
function inverse_root(G) {
  const size = G.length, scale = G.reduce((s, row, i) => s + row[i], 0)
  const eye = i => j => (i === j ? 1 : 0)
  const make = f => Array.from({ length: size }, (_, i) => Array.from({ length: size }, (_, j) => f(i, j)))
  const mul = (P, Q) => make((i, j) => P[i].reduce((s, v, k) => s + v * Q[k][j], 0))
  let Y = make((i, j) => G[i][j] / scale), Z = make((i, j) => eye(i)(j))
  for (let t = 0; t < 40; t++) {
    const ZY = mul(Z, Y), T = make((i, j) => (3 * eye(i)(j) - ZY[i][j]) / 2)
    Y = mul(Y, T)
    Z = mul(T, Z)
  }
  return make((i, j) => Z[i][j] / Math.sqrt(scale))
}


// The model

/** Float32Array from base64 half-precision numbers, as flow.py exports them. */
function halves(b64) {
  const bytes = Uint8Array.from(atob(b64), ch => ch.charCodeAt(0)), bits = new Uint16Array(bytes.buffer)
  return Float32Array.from(bits, h => {
    const sign = h & 0x8000 ? -1 : 1, power = (h >> 10) & 31, rest = h & 1023
    return sign * (power ? 2 ** (power - 15) * (1 + rest / 1024) : 2 ** -14 * rest / 1024)
  })
}


/** A model from exported weights on an n × n grid (n even): [nodes, clusters], each a level of the medium. */
export function create(spec, n) {
  const Z = spec.colors, H = 3 + Z, S = 2 * Z * spec.slots, half = n / 2
  const levels = spec.levels.map((v, k) => ({ g: k ? graph(half, 2) : graph(n, 1), C: v.C, D: v.out, Z, H, S,
    F: halves(v.F), W: halves(v.W), codes: v.codes.map(c => ({ ...c, unit: halves(c.unit), bias: halves(c.bias) })),
    slots: spec.slots, mix: spec.mix, protos: spec.protos, sight: spec.sight, rounds: spec.rounds }))
  const [fine, coarse] = levels, N = fine.g.N
  fine.up = coarse
  fine.parent = Int32Array.from({ length: N }, (_, j) => Math.floor(Math.floor(j / n) / 2) * half + Math.floor(j % n / 2))

  // Where node j lands when it goes along edge e of its cluster: the nearest node on the grid
  const clip = v => Math.min(Math.max(v, 0), n - 1)
  fine.land = (j, e) => clip(Math.floor(j / n) + coarse.g.rel[e][0]) * n + clip(j % n + coarse.g.rel[e][1])
  return { ...spec, Z, n, N, fine, coarse }
}


/** Mean of the four nodes of each cluster, per channel. */
function pool(fine, v) {
  const N = fine.g.N, M = fine.up.g.N, C = v.length / N, out = new Float32Array(C * M)
  for (let c = 0; c < C; c++) for (let j = 0; j < N; j++) out[c * M + fine.parent[j]] += v[c * N + j] / 4
  return out
}


/** A blank memory per level: past changes, value, carry, last frame. */
export function start(m, x) {
  const blank = (level, v) => ({ past: new Float32Array(level.S * level.g.N), value: v,
    carry: new Float32Array(2 * B * level.g.N), last: v })
  return [blank(m.fine, x), blank(m.coarse, pool(m.fine, x))]
}


/** Take in a frame: the newest change enters memory, the oldest leaves; clusters see their mean. */
export function see(m, mem, x) {
  const take = (level, { past, carry, last }, v) => {
    const K = level.Z * level.g.N, out = new Float32Array(past.length), end = past.length - 2 * K
    out.set(past.subarray(2 * K))
    for (let k = 0; k < K; k++) {
      out[end + k] = Math.max(v[k] - last[k], 0)
      out[end + K + k] = Math.max(last[k] - v[k], 0)
    }
    return { past: out, value: v, carry, last: v }
  }
  return [take(m.fine, mem[0], x), take(m.coarse, mem[1], pool(m.fine, x))]
}


/** Which nodes see any change around them. */
function awake(level, past) {
  const { g, S } = level, busy = new Uint8Array(g.N)
  for (let c = 0; c < S; c++) for (let j = 0; j < g.N; j++) if (past[c * g.N + j] > 0) busy[j] = 1
  return Uint8Array.from({ length: g.N }, (_, j) => {
    for (let e = g.at[j]; e < g.at[j + 1]; e++) if (busy[g.dst[e]]) return 1
    return 0
  })
}


/** Write the moments of channels v around node j into s from k on; returns the next free place. */
function moments(g, v, channels, j, s, k) {
  for (let c = 0; c < channels; c++, k += B) {
    for (let e = g.at[j]; e < g.at[j + 1]; e++) {
      const x = v[c * g.N + g.dst[e]]
      if (x !== 0) for (let b = 0; b < B; b++) s[k + b] += x * g.read[e * B + b]
    }
  }
  return k
}


/** What each node observes, without carry, parents and children: the first `S B` numbers are past change. */
function observe(level, mem) {
  const { g, S, Z, sight } = level, size = B * (S + (Z + 1) * sight), out = new Float32Array(size * g.N)
  const ones = new Float32Array(g.N).fill(1)
  for (let j = 0; j < g.N; j++) {
    const s = out.subarray(j * size, (j + 1) * size), k = moments(g, mem.past, S, j, s, 0)
    if (sight) moments(g, ones, 1, j, s, moments(g, mem.value, Z, j, s, k))
  }
  return { size, out }
}


/** The winning prototype of every node in each code layer (layers × N), -1 where nothing changes. Layer 1
 * matches what the node observes, layer k the moments of its neighbors' codes one layer below. */
function winners(level, obs, act) {
  const { g, codes, protos } = level, wins = codes.map(() => new Int16Array(g.N).fill(-1))
  codes.forEach(({ count, unit, bias }, k) => {
    const size = k ? protos * B : obs.size
    for (let j = 0; j < g.N; j++) {
      if (!act[j]) continue
      const match = Float32Array.from(bias, v => -v)
      const add = (d, v) => { for (let p = 0; p < count; p++) match[p] += v * unit[p * size + d] }
      if (!k) for (let d = 0; d < size; d++) add(d, obs.out[j * size + d])
      else for (let e = g.at[j]; e < g.at[j + 1]; e++) {
        const code = wins[k - 1][g.dst[e]]
        if (code >= 0) for (let b = 0; b < B; b++) add(code * B + b, g.read[e * B + b])
      }
      wins[k][j] = match.indexOf(Math.max(...match))
    }
  })
  return wins
}


/** All rounds of deciding: per round the shares over edges P (E), with the cluster U (N) and over colors Q
 * (Z × Z × N); and the last round's features h (mix × N). `above`: the cluster's intention per node,
 * `below`: the children's mean features and codes. */
function route(level, mem, obs, act, wins, above, below, rounds) {
  const { g, C, D, Z, H, S, F, W, mix, protos, up } = level, N = g.N, late = C - H * B  // what is heard comes last
  const add = (to, from, width, row, v) => { for (let i = 0; i < width; i++) to[i] += v * from[row * width + i] }

  // What stays the same every round, summed once per node: features before relu, and scores
  const h_base = new Float64Array(mix * N), a_base = new Float64Array(D * N), s = new Float32Array(late)
  for (let j = 0; j < N; j++) {
    let k = S * B
    s.set(obs.out.subarray(j * obs.size, j * obs.size + k))
    for (let c = 0; c < 2 * B; c++) s[k++] = mem.carry[c * N + j]
    for (let c = S * B; c < obs.size; c++) s[k++] = obs.out[j * obs.size + c]
    for (const more of [below, above]) if (more) for (let c = 0; c < more.length / N; c++) s[k++] = more[c * N + j]
    s[k] = 1
    const h = h_base.subarray(j * mix, (j + 1) * mix), a = a_base.subarray(j * D, (j + 1) * D)
    for (let c = 0; c < late; c++) if (s[c] !== 0) { add(h, F, mix, c, s[c]); add(a, W, D, c, s[c]) }
    if (act[j]) wins.forEach((w, k) => add(a, W, D, C + mix + k * protos + w[j], 1))
  }

  const tape = [], h_all = new Float32Array(mix * N), told = new Float32Array(H * B)
  const h = new Float64Array(mix), a = new Float64Array(D)
  let heard = new Float32Array(H * N)
  for (let r = 0; r <= rounds; r++) {
    const P = new Float32Array(g.E), U = new Float32Array(N), Q = new Float32Array(Z * Z * N)
    for (let j = 0; j < N; j++) {
      if (act[j] || r === rounds) {  // features; quiet nodes only show theirs to their cluster
        told.fill(0)
        moments(g, heard, H, j, told, 0)
        h.set(h_base.subarray(j * mix, (j + 1) * mix))
        told.forEach((v, c) => add(h, F, mix, late + c, v))
        if (r === rounds) for (let f = 0; f < mix; f++) h_all[f * N + j] = Math.max(h[f], 0)
      }
      if (!act[j]) {  // no change around: keep the value
        for (let e = g.at[j]; e < g.at[j + 1]; e++) if (g.dst[e] === j) P[e] = 1
        for (let z = 0; z < Z; z++) Q[(z * Z + z) * N + j] = 1
        continue
      }

      // Scores from state, features and codes; then shares
      a.set(a_base.subarray(j * D, (j + 1) * D))
      told.forEach((v, c) => add(a, W, D, late + c, v))
      for (let f = 0; f < mix; f++) if (h[f] > 0) add(a, W, D, C + f, h[f])
      const from = g.at[j], to = g.at[j + 1], edges = []
      for (let e = from; e < to; e++) {
        let v = 0
        for (let b = 0; b < B; b++) v += a[b] * g.score[e * B + b]
        edges.push(v)
      }
      const shares = softmax(up ? [...edges, a[D - 1]] : edges)
      for (let e = from; e < to; e++) P[e] = shares[e - from]
      if (up) U[j] = shares.at(-1)
      for (let z = 0; z < Z; z++)
        softmax(Array.from(a.subarray(B + z * Z, B + (z + 1) * Z))).forEach((v, b) => { Q[(z * Z + b) * N + j] = v })
    }
    heard = intent(level, P, Q, mem.value)
    tape.push({ P, U, Q })
  }
  return { tape, h: h_all }
}


/** Shares that add up to 1 from a list of scores. */
function softmax(score) {
  const top = Math.max(...score), ex = score.map(v => Math.exp(v - top)), sum = ex.reduce((s, v) => s + v, 0)
  return ex.map(v => v / sum)
}


/** Each node's intention (H × N): where (displacement, share that stays) and what its value turns into. */
function intent({ g, Z, H }, P, Q, value) {
  const N = g.N, out = new Float32Array(H * N)
  for (let e = 0; e < g.E; e++) {
    const j = g.src[e]
    out[j] += P[e] * g.rel[e][0]
    out[N + j] += P[e] * g.rel[e][1]
    if (g.dst[e] === j) out[2 * N + j] += P[e]
  }
  for (let j = 0; j < N; j++) {
    let mass = 1e-3
    for (let z = 0; z < Z; z++) mass += value[z * N + j]
    for (let z = 0; z < Z; z++) for (let b = 0; b < Z; b++)
      out[(3 + b) * N + j] += value[z * N + j] * Q[(z * Z + b) * N + j] / mass
  }
  return out
}


/** Every value turned by its color shares (Z × N). */
function turn({ g, Z }, value, Q) {
  const N = g.N, out = new Float32Array(Z * N)
  for (let z = 0; z < Z; z++) for (let b = 0; b < Z; b++) for (let j = 0; j < N; j++)
    out[b * N + j] += value[z * N + j] * Q[(z * Z + b) * N + j]
  return out
}


/** What arrives in each node (Z × N) when values turn, then move along edges or with their cluster. */
function forecast(level, value, { P, U, Q }, Pc) {
  const { g, Z, up } = level, N = g.N, turned = turn(level, value, Q), out = new Float32Array(Z * N)
  for (let z = 0; z < Z; z++) {
    for (let e = 0; e < g.E; e++) out[z * N + g.dst[e]] += turned[z * N + g.src[e]] * P[e]
    if (!up) continue
    for (let j = 0; j < N; j++) {
      const c = level.parent[j]
      if (U[j] > 0) for (let e = up.g.at[c]; e < up.g.at[c + 1]; e++)
        out[z * N + level.land(j, e)] += turned[z * N + j] * U[j] * Pc[e]
    }
  }
  return out
}


/** Move one level: the forecast and its new memory, whose carry says how each value got here. */
function advance(level, mem, last, Pc) {
  const { g, Z } = level, N = g.N, { P } = last, out = forecast(level, mem.value, last, Pc)
  const mass = new Float32Array(N), shape = new Float32Array(B * N), carry = new Float32Array(2 * B * N)
  for (let z = 0; z < Z; z++) for (let j = 0; j < N; j++) mass[j] += mem.value[z * N + j]
  for (let e = 0; e < g.E; e++) for (let b = 0; b < B; b++) shape[b * N + g.src[e]] += P[e] * g.score[e * B + b]
  for (let e = 0; e < g.E; e++) for (let b = 0; b < B; b++) {
    const flow = mass[g.src[e]] * P[e]
    carry[b * N + g.dst[e]] += flow * shape[b * N + g.src[e]]
    carry[(B + b) * N + g.dst[e]] += flow * g.score[e * B + b]
  }
  for (let j = 0; j < N; j++) {
    let total = 1e-3
    for (let z = 0; z < Z; z++) total += out[z * N + j]
    for (let c = 0; c < 2 * B; c++) carry[c * N + j] /= total
  }
  return { out, mem: { past: mem.past, value: out, carry, last: mem.last } }
}


/** One step. The nodes decide once without their clusters; the clusters read what the nodes found and
 * decide; the nodes decide again, hearing their cluster. Returns the forecast, memory, rounds and codes. */
export function step(m, mem, rounds = m.rounds) {
  const { fine, coarse } = m, N = m.N, [low, high] = mem
  const act = awake(fine, low.past), obs = observe(fine, low), wins = winners(fine, obs, act)
  const first = route(fine, low, obs, act, wins, new Float32Array(fine.H * N), null, rounds)

  // Clusters read the mean features and codes of their nodes
  const M = coarse.g.N, feed = new Float32Array((m.mix + wins.length * m.protos) * M)
  feed.set(pool(fine, first.h))
  wins.forEach((w, k) => w.forEach((code, j) => {
    if (code >= 0) feed[(m.mix + k * m.protos + code) * M + fine.parent[j]] += 0.25
  }))
  const act_up = awake(coarse, high.past), obs_up = observe(coarse, high)
  const above = route(coarse, high, obs_up, act_up, winners(coarse, obs_up, act_up), null, feed, rounds).tape.at(-1)
  const wish = intent(coarse, above.P, above.Q, high.value), told = new Float32Array(fine.H * N)
  for (let c = 0; c < fine.H; c++) for (let j = 0; j < N; j++) told[c * N + j] = wish[c * M + fine.parent[j]]

  const { tape } = route(fine, low, obs, act, wins, told, null, rounds)
  const a = advance(fine, low, tape.at(-1), above.P), b = advance(coarse, high, above, null)
  return { out: a.out, mem: [a.mem, b.mem], rounds: tape, above, wins }
}


// Lessons, scores, runs

/** What the next frame teaches node j: more (+) or less (−) along each move of its 3 × 3 square, and with
 * its cluster; from truth / forecast where the value landed. */
export function lesson(m, value, run, truth) {
  const { fine, N, Z } = m, { P, U, Q } = run.rounds.at(-1), { g, up } = fine
  const turned = turn(fine, value, Q), ratio = run.out.map((v, k) => truth[k] / (v + 1e-2))
  const moves = new Float32Array(9 * N), group = new Float32Array(N)
  const worth = (j, to) => {
    let v = 0
    for (let z = 0; z < Z; z++) v += turned[z * N + j] * ratio[z * N + to]
    return v
  }
  for (let j = 0; j < N; j++) {
    const c = fine.parent[j]
    let joint = 0
    for (let e = up.g.at[c]; e < up.g.at[c + 1]; e++) joint += run.above.P[e] * worth(j, fine.land(j, e))
    let mean = U[j] * joint
    for (let e = g.at[j]; e < g.at[j + 1]; e++) mean += P[e] * worth(j, g.dst[e])
    for (let e = g.at[j]; e < g.at[j + 1]; e++) moves[g.move[e] * N + j] = P[e] * (worth(j, g.dst[e]) - mean)
    group[j] = U[j] * (joint - mean)
  }
  return { moves, group }
}


/** How much of the value arriving since `start` lands where it should, 0..1 (null if nothing moved). */
export function overlap(hat, truth, start) {
  let both = 0, a = 0, b = 0
  for (let j = 0; j < truth.length; j++) {
    const u = Math.max(Math.min(hat[j], 1) - start[j], 0), v = Math.max(truth[j] - start[j], 0)
    both += Math.min(u, v); a += u; b += v
  }
  return b > 0.1 ? 2 * both / (a + b) : null
}


/** Shares over edges as 3 × 3 squares (9 × N). */
function squares(g, P) {
  const out = new Float32Array(9 * g.N)
  P.forEach((v, e) => { out[g.move[e] * g.N + g.src[e]] = v })
  return out
}


/** A protocol run: blocks of { mode: 'see' | 'blind', length } on one scene. Seeing, the model takes in the
 * frame; blind, its own forecast. Returns per step the frame, what the model took in, its forecast, every
 * round's shares, the clusters' value and shares, codes, the lesson, and traces. */
export function simulate(spec, world, blocks, { rounds, seed }) {
  const m = create(spec, world.size), { N, Z, fine, coarse } = m, M = coarse.g.N, L = spec.depth
  const sc = scene(world, seed), T = blocks.reduce((s, b) => s + b.length, 0), many = c => new Float32Array(T * c)
  const log = { frame: many(Z * N), view: many(Z * N), forecast: many(Z * N), shares: many((rounds + 1) * 9 * N),
    group: many(N), turn: many(Z * Z * N), above: many(9 * M), held: many(M), codes: new Int16Array(T * L * N),
    lessons: many(9 * N), group_lesson: many(N), changed: many(N) }
  const trace = { overlap: many(1), sure: many(1), alone: many(1), joined: many(1), kinds: many(1), moving: many(1),
    miss: many(1), blind: new Uint8Array(T) }
  const modes = blocks.flatMap(b => Array(b.length).fill(b.mode))

  let x = sc.frame(), mem = start(m, x), seen = x, hat = x, score = 0
  for (let t = 0; t < T; t++) {
    const blind = modes[t] === 'blind' && t > 0
    const input = blind ? hat.map(v => Math.min(Math.max(v, 0), 1)) : x
    if (!blind) seen = x
    mem = see(m, mem, input)
    const before = mem, run = step(m, mem, rounds)
    mem = run.mem
    sc.step()
    const next = sc.frame(), { U, Q } = run.rounds.at(-1), taught = lesson(m, input, run, next)
    hat = run.out

    const put = (key, values, k = 0) => log[key].set(values, (t * log[key].length / T) + k)
    put('frame', x)
    put('view', input)
    put('forecast', hat)
    const maps = run.rounds.map(r => squares(fine.g, r.P))
    maps.forEach((s, k) => put('shares', s, k * 9 * N))
    put('group', U)
    put('turn', Q)
    put('above', squares(coarse.g, run.above.P))
    for (let z = 0; z < Z; z++) for (let c = 0; c < M; c++) log.held[t * M + c] += before[1].value[z * M + c]
    run.wins.forEach((w, k) => put('codes', w, k * N))
    put('lessons', taught.moves)
    put('group_lesson', taught.group)

    // Traces: overlap since the last frame seen; over the nodes that see change, how sure they are alone and
    // after listening, and the share they hand to their cluster
    const o = sc.fresh ? null : overlap(hat, next, seen), newest = before[0].past.length - 2 * Z * N
    score = o ?? score
    let sure = 0, alone = 0, joined = 0, moving = 0, miss = 0
    for (let j = 0; j < N; j++) {
      let change = 0, top = U[j], first = run.rounds[0].U[j]
      for (let z = 0; z < 2 * Z; z++) change += before[0].past[newest + z * N + j]
      log.changed[t * N + j] = change
      if (change < 0.1) continue
      for (let e = 0; e < 9; e++) {
        top = Math.max(top, maps.at(-1)[e * N + j])
        first = Math.max(first, maps[0][e * N + j])
      }
      moving++
      sure += top
      alone += first
      joined += U[j]
    }
    for (let j = 0; j < Z * N; j++) miss += Math.abs(next[j] - Math.min(hat[j], 1)) / N
    const mean = v => (moving ? v / moving : 0)
    Object.entries({ overlap: score, sure: mean(sure), alone: mean(alone), joined: mean(joined), moving, miss, blind,
      kinds: new Set(run.wins.at(-1).filter(v => v >= 0)).size }).forEach(([k, v]) => { trace[k][t] = v })
    x = next
  }
  return { n: T, m, ...log, ...trace }
}
