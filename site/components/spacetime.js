/**
 * The space-time medium in the browser: a port of scripts/routing.py for one run, with weights trained in
 * Python (site/assets/spacetime). Every cell holds a value per channel; each step it reads its state,
 * decides over a few rounds where its value goes (shares over 9 moves) and what it turns into (shares
 * over channels), and the values move. Arrays are channel-major: index = channel × n² + cell.
 * Checked against Python by scripts/parity.py.
 */
import { scene } from './scenes.js'


// Moves (dy, dx) in reading order; the middle one, 4, is staying
export const MOVES = [-1, 0, 1].flatMap(dy => [-1, 0, 1].map(dx => [dy, dx]))


/** Float32Array from base64 bytes, as routing.py exports them. */
function floats(b64) {
  const bytes = Uint8Array.from(atob(b64), ch => ch.charCodeAt(0))
  return new Float32Array(bytes.buffer)
}


/** A model from exported weights; n is the grid side it runs on (any size). */
export function create(spec, n) {
  const Z = spec.colors, L = 1 + spec.hidden, K = Z * L
  const fixed = spec.C - 81 * L, N = n * n

  // Each cell's neighbor along each move, -1 off the grid
  const nb = Int32Array.from({ length: 9 * N }, (_, k) => {
    const j = Math.floor(k / 9), r = Math.floor(j / n) + MOVES[k % 9][0], c = j % n + MOVES[k % 9][1]
    return r < 0 || r >= n || c < 0 || c >= n ? -1 : r * n + c
  })
  return { ...spec, Z, L, K, n, N, fixed, nb, F: floats(spec.F), W: floats(spec.W) }
}


/** The neighbor of cell j along move e, or -1 off the grid. */
export function near(m, j, e) {
  return m.nb[j * 9 + e]
}


/** A blank memory: past changes, value of all channels, carried shares, last frame. */
export function start(m, x) {
  const value = new Float32Array(m.K * m.N)
  value.set(x)
  return { past: new Float32Array(2 * m.Z * m.slots * m.N), value,
    carry: new Float32Array(9 * m.L * m.N), last: x.slice() }
}


/** Take in a frame: the newest change enters memory, the oldest leaves. Hidden channels keep what was
 * seen here while the cell was quiet. */
export function see(m, mem, x) {
  const { Z, N } = m, P = 2 * Z * m.slots
  const past = new Float32Array(P * N)
  past.set(mem.past.subarray(2 * Z * N))
  for (let j = 0; j < Z * N; j++) {
    past[(P - 2 * Z) * N + j] = Math.max(x[j] - mem.last[j], 0)
    past[(P - Z) * N + j] = Math.max(mem.last[j] - x[j], 0)
  }
  const value = mem.value.slice()
  value.set(x)
  if (m.hidden) {
    for (let j = 0; j < N; j++) {
      let busy = 0
      for (let p = 0; p < P; p++) busy = Math.max(busy, past[p * N + j])
      if (busy < 0.05) for (let z = 0; z < Z; z++) value[(Z + z) * N + j] = x[z * N + j]
    }
  }
  return { past, value, carry: mem.carry, last: x.slice() }
}


/** Each cell's state that does not change between rounds (fixed × N): past changes around it, carried
 * shares, with --sight the frame and the grid's edge, the hidden values around it, a constant. */
function fixed_state(m, mem) {
  const { N, Z, L } = m, out = new Float32Array(m.fixed * N), P = 2 * Z * m.slots
  const planes = [[mem.past, P, true], [mem.carry, 9 * L, false]]
  const edge = new Float32Array(N).fill(1)
  for (let j = 0; j < N; j++) {
    let k = j * m.fixed
    const put = (arr, channels, around) => {
      for (let c = 0; c < channels; c++) {
        if (!around) { out[k++] = arr[c * N + j]; continue }
        for (let e = 0; e < 9; e++) {
          const i = near(m, j, e)
          out[k++] = i < 0 ? 0 : arr[c * N + i]
        }
      }
    }
    for (const [arr, channels, around] of planes) put(arr, channels, around)
    if (m.sight) {
      put(mem.value, Z, true)
      put(edge, 1, true)
    }
    if (m.hidden) put(mem.value.subarray(Z * N), Z, true)
    out[k] = 1
  }
  return out
}


/** One round for every cell: shares over moves P (L × 9 × N) and over channels Q (K × K × N), given the
 * neighbors' shares of the last round. */
function round(m, base, last) {
  const { N, L, K, C, mix, out: D, F, W, fixed } = m
  const P = new Float32Array(9 * L * N), Q = new Float32Array(K * K * N)
  const s = new Float32Array(C), h = new Float32Array(mix), score = new Float32Array(D)
  const seen = 18 * m.Z * m.slots  // the past changes around the cell lead its state
  for (let j = 0; j < N; j++) {
    s.set(base.subarray(j * fixed, (j + 1) * fixed))
    if (!s.subarray(0, seen).some(v => v > 0)) {  // no change around: keep the value, do not decide
      for (let l = 0; l < L; l++) P[(l * 9 + 4) * N + j] = 1
      for (let a = 0; a < K; a++) Q[(a * K + a) * N + j] = 1
      continue
    }
    for (let c = 0; c < 9 * L; c++) for (let e = 0; e < 9; e++) {
      const i = near(m, j, e)
      s[fixed + c * 9 + e] = i < 0 ? 0 : last[c * N + i]
    }
    h.fill(0)
    score.fill(0)
    for (let c = 0; c < C; c++) {  // features h = relu(s F), scores = [s, h] W
      const v = s[c]
      if (v === 0) continue
      for (let f = 0; f < mix; f++) h[f] += v * F[c * mix + f]
      for (let d = 0; d < D; d++) score[d] += v * W[c * D + d]
    }
    for (let f = 0; f < mix; f++) {
      if (h[f] <= 0) continue
      for (let d = 0; d < D; d++) score[d] += h[f] * W[(C + f) * D + d]
    }
    for (let l = 0; l < L; l++) softmax(score, l * 9, 9, P, l * 9, N, j)
    for (let a = 0; a < K; a++) softmax(score, 9 * L + a * K, K, Q, a * K, N, j)
  }
  return { P, Q }
}


/** Softmax of score[from .. from + n) into out[(to + i) × N + j]. */
function softmax(score, from, n, out, to, N, j) {
  let top = -Infinity, sum = 0
  for (let i = 0; i < n; i++) top = Math.max(top, score[from + i])
  for (let i = 0; i < n; i++) sum += Math.exp(score[from + i] - top)
  for (let i = 0; i < n; i++) out[(to + i) * N + j] = Math.exp(score[from + i] - top) / sum
}


/** What arrives in each cell when every value moves by P and turns by Q (K × N), and the shares that
 * brought it (carry, L × 9 × N). */
function transport(m, value, P, Q) {
  const { N, Z, L, K } = m, out = new Float32Array(K * N), carry = new Float32Array(9 * L * N)
  const turned = new Float32Array(K)
  for (let j = 0; j < N; j++) {
    for (let l = 0; l < L; l++) {
      turned.fill(0)
      for (let z = 0; z < Z; z++) {
        const a = l * Z + z, v = value[a * N + j]
        if (v !== 0) for (let b = 0; b < K; b++) turned[b] += v * Q[(a * K + b) * N + j]
      }
      for (let e = 0; e < 9; e++) {
        const i = near(m, j, e), p = P[(l * 9 + e) * N + j]
        if (i < 0) continue
        for (let b = 0; b < K; b++) {
          const sent = turned[b] * p
          out[b * N + i] += sent
          const lt = Math.floor(b / Z)
          for (let k = 0; k < 9; k++) carry[(lt * 9 + k) * N + i] += sent * P[(l * 9 + k) * N + j]
        }
      }
    }
  }
  for (let lt = 0; lt < L; lt++) for (let i = 0; i < N; i++) {
    let mass = 1e-3
    for (let z = 0; z < Z; z++) mass += out[(lt * Z + z) * N + i]
    for (let k = 0; k < 9; k++) carry[(lt * 9 + k) * N + i] /= mass
  }
  return { out, carry }
}


/** One step: rounds of listening, then every value moves and turns. Returns the forecast (K × N), the new
 * memory, and each round's shares. */
export function step(m, mem) {
  const base = fixed_state(m, mem), rounds = []
  let last = new Float32Array(9 * m.L * m.N)
  for (let r = 0; r <= m.rounds; r++) {
    rounds.push(round(m, base, last))
    last = rounds[r].P
  }
  const { P, Q } = rounds.at(-1), { out, carry } = transport(m, mem.value, P, Q)
  const value = mem.value.slice()
  value.set(out.subarray(0, m.Z * m.N))
  return { out, rounds, mem: { past: mem.past, value, carry, last: mem.last } }
}


/** The lesson for the seen layer's moves (9 × N): per cell and move, more (+) or less (−) should have
 * been sent, from truth / forecast where the value landed. */
export function lesson(m, value, P, Q, truth) {
  const { N, Z, K } = m, { out } = transport(m, value, P, Q), d = new Float32Array(9 * N)
  const ratio = new Float32Array(K * N).fill(1)  // nothing is known of the hidden
  for (let j = 0; j < Z * N; j++) ratio[j] = truth[j] / (out[j] + 1e-2)
  const g = new Float32Array(9)
  for (let j = 0; j < N; j++) {
    let mean = 0
    for (let e = 0; e < 9; e++) {
      const i = near(m, j, e)
      g[e] = 0
      if (i >= 0) for (let z = 0; z < Z; z++) for (let b = 0; b < K; b++)
        g[e] += value[z * N + j] * Q[(z * K + b) * N + j] * ratio[b * N + i]
      mean += P[e * N + j] * g[e]
    }
    for (let e = 0; e < 9; e++) d[e * N + j] = P[e * N + j] * (g[e] - mean)
  }
  return d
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


/** A protocol run: blocks of { mode: 'see' | 'blind', length } on one scene. Seeing, the model takes in
 * the frame; blind, its own forecast. Returns per step the frame, what the model took in, its forecast,
 * every round's move shares, the channel shares, the lesson, the hidden memory, and traces. */
export function simulate(spec, world, blocks, { rounds, seed }) {
  const m = { ...create(spec, world.size), rounds }, { N, Z } = m
  const sc = scene(world, seed), T = blocks.reduce((s, b) => s + b.length, 0)
  const frame = new Float32Array(T * Z * N), view = new Float32Array(T * Z * N)
  const forecast = new Float32Array(T * Z * N), memo = new Float32Array(T * Z * N)
  const shares = new Float32Array(T * (rounds + 1) * 9 * N), turn = new Float32Array(T * m.K * m.K * N)
  const lessons = new Float32Array(T * 9 * N), changed = new Float32Array(T * N)
  const trace = { overlap: new Float32Array(T), sure: new Float32Array(T), alone: new Float32Array(T),
    moving: new Float32Array(T), miss: new Float32Array(T), blind: new Uint8Array(T) }
  const modes = blocks.flatMap(b => Array(b.length).fill(b.mode))

  let x = sc.frame(), mem = start(m, x), seen = x, hat = x, score = 0
  for (let t = 0; t < T; t++) {
    const blind = modes[t] === 'blind' && t > 0
    const input = blind ? hat.map(v => Math.min(Math.max(v, 0), 1)) : x
    if (!blind) seen = x
    mem = see(m, mem, input)
    const value = mem.value, run = step(m, mem)
    mem = run.mem
    sc.step()
    const next = sc.frame(), { P, Q } = run.rounds.at(-1)
    hat = run.out.subarray(0, Z * N)

    frame.set(x, t * Z * N)
    view.set(input, t * Z * N)
    forecast.set(hat, t * Z * N)
    if (m.hidden) memo.set(value.subarray(Z * N, 2 * Z * N), t * Z * N)
    run.rounds.forEach((r, k) => shares.set(r.P.subarray(0, 9 * N), (t * (rounds + 1) + k) * 9 * N))
    turn.set(Q, t * m.K * m.K * N)
    lessons.set(lesson(m, value, P, Q, next), t * 9 * N)

    // Traces: overlap since the last frame seen, how sure the moving cells are alone and after listening
    const o = sc.fresh ? null : overlap(hat, next, seen)
    score = o ?? score
    let sure = 0, alone = 0, moving = 0, miss = 0
    for (let j = 0; j < N; j++) {
      let change = 0
      for (let z = 0; z < Z; z++) {
        change += mem.past[(2 * Z * m.slots - 2 * Z + z) * N + j] + mem.past[(2 * Z * m.slots - Z + z) * N + j]
      }
      changed[t * N + j] = change
      if (change < 0.1) continue
      moving++
      let top = 0, first = 0
      for (let e = 0; e < 9; e++) {
        top = Math.max(top, P[e * N + j])
        first = Math.max(first, run.rounds[0].P[e * N + j])
      }
      sure += top
      alone += first
    }
    trace.overlap[t] = score
    trace.sure[t] = moving ? sure / moving : 0
    trace.alone[t] = moving ? alone / moving : 0
    trace.moving[t] = moving
    for (let j = 0; j < Z * N; j++) miss += Math.abs(next[j] - Math.min(hat[j], 1)) / N
    trace.miss[t] = miss
    trace.blind[t] = blind
    x = next
  }
  return { n: T, m, frame, view, forecast, memo, shares, turn, lessons, changed, ...trace }
}
