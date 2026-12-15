/**
 * The current cell (the estimator) and its protocol runner: a port of one cell of
 * arlu/layer.py (one weighted sum, its own weights). scripts/parity.py checks that both agree.
 */
import { SIDE, stimulus } from './arlu.js'
import { normal, seeded } from './random.js'


export const DEFAULTS = { eta: 1, rho: 0.05, theta: 2 }
export const SETTINGS = { sigma: 0.1, rest: 0 }  // input noise; target between presentations
export const H = 0.1, EPS = 0.01  // seconds per step; floor of the error spread
const MID = 0.5, HALF = 0.55  // the estimate is squashed into [0, 1] plus a margin of 0.1

// Sets of patterns shown in turn, each with its own target
export const SETS = {
  and: [['top', 0], ['bottom', 0], ['flash', 1]],
  xor: [['top', 1], ['bottom', 1], ['flash', 0]],
}


/** A cell with no weights yet. */
export function rest(n) {
  return { w: new Float64Array(n), b: 0, v: 0 }
}


/** Advance one step in place on input x with target T, learning if `learn` (0 to 1). Returns the
 * estimate z, error e, surprise a, and the gain of the lesson, all from before the step. */
export function step(s, x, T, P, learn = 1) {
  let sum = s.b, power = 1
  for (let i = 0; i < x.length; i++) { sum += s.w[i] * x[i]; power += x[i] * x[i] }
  const z = MID + HALF * Math.tanh((sum - MID) / HALF), e = T - z, spread = s.v + EPS
  const a = e * e >= P.theta ** 2 * spread ? 1 : 0

  // Normalized LMS, then the usual squared error, both only while learning
  const gain = learn * H * P.eta / (EPS + power) * e
  for (let i = 0; i < x.length; i++) s.w[i] += gain * x[i]
  s.b += gain
  s.v += H * P.rho * learn * (e * e - s.v)
  return { z, e, a, gain, limit: P.theta * Math.sqrt(spread) }
}


/** The pattern and target of block cfg at time t within it; pattern null between presentations. */
export function shown(cfg, t, rest_target) {
  const since = t - cfg.onset
  const on = cfg.pattern !== 'off' && since >= 0 && (since + 1e-9) % cfg.period < cfg.duration
  if (!on) return { pattern: null, target: rest_target }
  const set = SETS[cfg.pattern]
  if (!set) return { pattern: cfg.pattern, target: cfg.target }
  const [pattern, target] = set[Math.floor((since + 1e-9) / cfg.period) % set.length]
  return { pattern, target }
}


/**
 * Run a protocol from rest. Blocks are {pattern, length, duration, period, amplitude, onset, target,
 * learn}, times in seconds. Records every step: the state before it and what it did.
 */
export function simulate(P, blocks, { sigma, rest: rest_target } = SETTINGS) {
  const N = SIDE * SIDE, steps = blocks.map(b => Math.round(b.length / H))
  const n = steps.reduce((a, b) => a + b, 0)
  const series = () => new Float32Array(n), maps = () => new Float32Array(n * N)
  const run = { n, T: n * H, x: maps(), w: maps(), c: maps(), wm: series(), cm: series(),
    z: series(), t: series(), e: series(), a: series(), b: series(), limit: series(),
    on: new Uint8Array(n) }
  const s = rest(N), random = seeded(1)
  let k = 0

  blocks.forEach((cfg, j) => {
    const inputs = Object.fromEntries((SETS[cfg.pattern] ?? [[cfg.pattern]]).map(([pattern]) =>
      [pattern, stimulus({ ...cfg, pattern }, SIDE, seeded(j + 2))]))
    for (let i = 0; i < steps[j]; i++, k++) {
      const { pattern, target } = shown(cfg, i * H, rest_target)
      const clean = pattern ? inputs[pattern](i * H + 1e-9) : null
      const x = new Float64Array(N).map((_, p) => (clean ? clean[p] : 0) + sigma * normal(random))
      run.x.set(x, k * N); run.w.set(s.w, k * N)
      run.b[k] = s.b; run.t[k] = target; run.on[k] = pattern ? 1 : 0
      run.wm[k] = s.w.reduce((m, v) => m + Math.abs(v), 0) / N
      const out = step(s, x, target, P, cfg.learn ? 1 : 0)
      run.z[k] = out.z; run.e[k] = out.e; run.a[k] = out.a; run.limit[k] = out.limit
      run.c.set(x.map(v => out.gain * v), k * N)
      run.cm[k] = Math.abs(out.gain) * x.reduce((m, v) => m + Math.abs(v), 0) / N
    }
  })
  return run
}
