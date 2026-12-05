/**
 * ARLU model v1, stimuli, and protocol runner for the browser: a port of arlu/model.py,
 * arlu/stimuli.py, and arlu/simulate.py (discrete mode).
 * Keep in step with the Python package; scripts/parity.py checks that both agree.
 */

export const DEFAULTS = {
  eta: 0.5, rho: 0.05, c_a: 0.2, c_w: 0.1, f: 0.1, phi: 0.0, b: 0.0, s: 0.1,
}
export const SETTINGS = { h: 0.01, w0: 0.5 }  // execution settings, not model parameters

export const PATTERNS = ['off', 'flash', 'loom', 'bar', 'dot', 'noise', 'cycle']
export const CYCLE = ['flash', 'loom', 'bar', 'dot', 'noise']  // order used by 'cycle'
export const SIDE = 10
const NOISE_FRAME = 0.1  // seconds between noise refreshes


/** Fully resourced neuron with no pending evidence and uniform weights w0. */
export function rest(n, w0) {
  return { R: 1, w: new Float64Array(n).fill(w0), z: new Float64Array(n) }
}


/** Signed temporal preference p(t) in [-1, 1]. */
export function preference(t, P) {
  return (Math.sin(2 * Math.PI * P.f * t + P.phi) + P.b) / (1 + Math.abs(P.b))
}


/** 1 - exp(-a h): fraction of the way to target after h at rate a. */
function gain(a, h) { return -Math.expm1(-a * h) }


/**
 * Advance one frozen-coefficient exponential step in place; returns the snapshot used.
 * Every quantity is read from the old state before any variable moves.
 */
export function step(s, x, t, P, h) {
  const n = x.length, R = s.R
  let drive = 0, tags = 0
  for (let i = 0; i < n; i++) { drive += s.w[i] * x[i]; tags += Math.abs(s.z[i]) }

  const y = R * drive >= P.s * n ? 1 : 0
  const p = preference(t, P)
  const D = 1 + tags, k = P.eta * R / D, L = tags / D

  // Weights toward 1 or 0 at rate |q|; tags toward the preference while consumed at rate k
  for (let i = 0; i < n; i++) {
    const q = k * s.z[i], A = P.eta * R * x[i], a_z = A + k
    if (q !== 0) s.w[i] += gain(Math.abs(q), h) * ((q > 0 ? 1 : 0) - s.w[i])
    if (a_z > 0) s.z[i] += gain(a_z, h) * (A * p / a_z - s.z[i])
  }

  // Resources: every drain is proportional to R
  const a_R = P.rho + P.c_a * y + P.c_w * P.eta * L
  s.R = R + gain(a_R, h) * (P.rho / a_R - R)

  return { y, p, drive, Q: P.eta * R * L, use: P.c_a * R * y + P.c_w * P.eta * R * L }
}


/** Phase in [0, 1) within the current presentation, or null between presentations. */
export function phase_at(t, duration, period, onset = 0) {
  const s = t - onset
  if (s < 0 || s % period >= duration) return null
  return (s % period) / duration
}


/** One frame of `pattern` at `phase`, as a flat row-major array of side * side pixels. */
export function frame(pattern, phase, side = SIDE, random = Math.random) {
  const out = new Float64Array(side * side)

  for (let r = 0; r < side; r++) {
    for (let c = 0; c < side; c++) {
      const col = c + 0.5, row = r + 0.5
      out[r * side + c] = pixel(pattern, phase, side, col, row, random) ? 1 : 0
    }
  }
  return out
}


/** Whether one pixel center is lit; geometry mirrors arlu/stimuli.py. */
function pixel(pattern, phase, side, col, row, random) {
  if (pattern === 'flash') return true

  if (pattern === 'loom') {
    const r = 0.5 / (1 - 0.95 * phase)
    return Math.hypot(col - side / 2, row - side / 2) < r
  }

  if (pattern === 'bar') return Math.abs(col - (phase * (side + 2) - 1)) < 1

  if (pattern === 'dot') {
    const a = 2 * Math.PI * phase
    const cx = side * (0.3 + 0.12 * Math.cos(a)), cy = side * (0.3 + 0.12 * Math.sin(a))
    return Math.hypot(col - cx, row - cy) < 0.9
  }

  if (pattern === 'noise') return random() < 0.2

  return false
}


/** Pattern shown at time t: fixed, or for `cycle` the next pattern each presentation. */
export function pattern_at(pattern, t, period, onset = 0) {
  if (pattern !== 'cycle') return pattern
  return CYCLE[Math.floor((t - onset) / period) % CYCLE.length]
}


/** Stimulus source for one block, with its own noise clock; call input(t) once per step. */
export function stimulus(cfg, side = SIDE, random = Math.random) {
  let noise = null, last = -Infinity
  const blank = new Float64Array(side * side)

  return function input(t) {
    const onset = cfg.onset ?? 0
    const phase = phase_at(t, cfg.duration, cfg.period, onset)
    const pattern = pattern_at(cfg.pattern, t, cfg.period, onset)
    if (phase === null || pattern === 'off') return blank

    // Noise refreshes on its own clock so it is independent of dt
    let img
    if (pattern === 'noise') {
      if (t - last >= NOISE_FRAME - 1e-9) { noise = frame('noise', phase, side, random); last = t }
      img = noise
    } else {
      img = frame(pattern, phase, side)
    }
    return cfg.amplitude === 1 ? img : img.map(v => v * cfg.amplitude)
  }
}


/**
 * Run a protocol of stimulus blocks from rest; mirrors simulate.run over stimuli.protocol.
 * Blocks are {pattern, length, duration, period, amplitude, onset} in seconds. Records the
 * pre-step state every `stride` steps, with stride grown so at most `max_samples` are kept.
 */
export function simulate(P, blocks, { h = SETTINGS.h, w0 = SETTINGS.w0 } = {},
    max_samples = 4000) {
  const steps = blocks.map(b => Math.round(b.length / h))
  const total = steps.reduce((a, b) => a + b, 0)
  const stride = Math.max(10, Math.ceil(total / max_samples))
  const n = Math.ceil(total / stride), N = SIDE * SIDE
  const run = { dt: h, stride, n, T: total * h, starts: [],
    R: new Float64Array(n), y: new Float64Array(n), p: new Float64Array(n),
    drive: new Float64Array(n), Q: new Float64Array(n), use: new Float64Array(n),
    zm: new Float64Array(n), wm: new Float64Array(n), x: new Float32Array(n * N),
    z: new Float32Array(n * N), w: new Float32Array(n * N) }
  const s = rest(N, w0)
  let k = 0

  blocks.forEach((block, b) => {
    run.starts.push(k * h)
    const input = stimulus(block, SIDE, seeded(b + 1))

    for (let j = 0; j < steps[b]; j++, k++) {
      const x = input(j * h)
      const i = k % stride === 0 ? k / stride : -1
      if (i >= 0) record(run, i, s, x)
      const out = step(s, x, k * h, P, h)
      if (i >= 0) {
        run.y[i] = out.y; run.p[i] = out.p; run.drive[i] = out.drive
        run.Q[i] = out.Q; run.use[i] = out.use
      }
    }
  })
  return run
}


/** Copy the pre-step state into sample i of a run. */
function record(run, i, s, x) {
  const N = x.length, at = i * N
  run.R[i] = s.R
  run.x.set(x, at); run.z.set(s.z, at); run.w.set(s.w, at)
  run.zm[i] = mean(s.z); run.wm[i] = mean(s.w)
}


/** Deterministic uniform random source (mulberry32), so noise runs repeat exactly. */
function seeded(seed) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6D2B79F5) >>> 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}


function mean(a) { let m = 0; for (const v of a) m += v; return m / a.length }
