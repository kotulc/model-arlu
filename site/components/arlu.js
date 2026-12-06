/**
 * ARLU model v2, stimuli, and protocol runner for the browser: a port of arlu/model.py,
 * arlu/stimuli.py, and arlu/simulate.py (discrete mode).
 * Keep in step with the Python package; scripts/parity.py checks that both agree.
 */

export const DEFAULTS = { rho: 0.05, c_a: 0.1, f: 0.1, phi: 0.0, W: 5.0, lam: 0.002 }
// Execution settings, not model parameters: timestep, initial weight and its spread (weights
// drawn uniformly from w0 ± spread, clipped to [-1, 1]), connection density
export const SETTINGS = { h: 0.01, w0: 0.5, spread: 0, density: 1.0 }
export const TARGET = 0.5     // resource equilibrium the cell regulates toward
export const THRESHOLD = 1.0  // activation threshold: the unit of drive

export const PATTERNS = ['off', 'flash', 'loom', 'bar', 'dot', 'noise', 'cycle']
export const CYCLE = ['flash', 'loom', 'bar', 'dot', 'noise']  // order used by 'cycle'
export const SIDE = 10
const NOISE_FRAME = 0.1  // seconds between noise refreshes


/**
 * Fully resourced neuron: weights uniform in w0 ± spread (clipped to [-1, 1]), connections kept
 * with probability density, empty window.
 */
export function rest(n, w0, density = 1, random = Math.random, spread = 0) {
  const m = new Float64Array(n).map(() => (density >= 1 || random() < density ? 1 : 0))
  const draw = () => Math.max(-1, Math.min(1, w0 + spread * (2 * random() - 1)))
  const w = spread > 0 ? new Float64Array(n).map(draw) : new Float64Array(n).fill(w0)
  return { R: 1, w, m, z: new Float64Array(n), R_sum: 0, T_stim: 0 }
}


/** Preference bias from resources: log-odds ln(R / (1 - R)), infinite at R = 0 or 1. */
export function bias(R) {
  if (R <= 0) return -Infinity
  if (R >= 1) return Infinity
  return Math.log(R / (1 - R))
}


/** Signed temporal preference p in [-1, 1]: the rhythm shifted by the resource bias. */
export function preference(t, R, P) {
  const b = bias(R)
  if (!Number.isFinite(b)) return Math.sign(b)
  return (Math.sin(2 * Math.PI * P.f * t + P.phi) + b) / (1 + Math.abs(b))
}


/** Target firing fraction y* = rho / (2 c_a): mean dR/dt = 0 at R = TARGET. */
export function duty(P) { return P.c_a > 0 ? P.rho * (1 - TARGET) / P.c_a : 1 }


/** 1 - exp(-a h): fraction of the way to target after h at rate a. */
function gain(a, h) { return -Math.expm1(-a * h) }


/**
 * Advance one step in place within a window; returns the snapshot used. Activation,
 * preference, and tag evidence are read before R moves by its exact exponential step.
 */
export function step(s, x, t, P, h) {
  const n = x.length, R = s.R
  let drive = 0, present = false
  for (let i = 0; i < n; i++) {
    if (s.m[i] && x[i]) { drive += s.w[i] * x[i]; present = true }
  }

  const y = R * drive > THRESHOLD ? 1 : 0
  const p = preference(t, R, P)

  // Tags (preference plus firing against the target duty) and the resource average
  // accumulate only on steps with a stimulus
  if (present) {
    const e = p + duty(P) - y
    for (let i = 0; i < n; i++) {
      if (!s.m[i]) continue
      if (x[i]) s.z[i] += x[i] * e * h
      // Unused while stimulated: dw/dt = -lam w|w|, stepped exactly
      else s.w[i] /= 1 + P.lam * h * Math.abs(s.w[i])
    }
    s.R_sum += R * h
    s.T_stim += h
  }

  // Resources: recovery toward 1 at rate rho, shifted down by the fixed drain while active
  s.R = Math.max(0, R + gain(P.rho, h) * (1 - P.c_a * y / P.rho - R))
  return { y, p, drive, use: P.c_a * y }
}


/** Whether the step from t to t + h ends a window. */
export function closes(t, h, P) {
  return Math.round((t + h) / h) % Math.max(1, Math.round(P.W / h)) === 0
}


/** Close a window in place: share the budget |E| among tags, move weights; returns E. */
export function consolidate(s) {
  const E = s.T_stim === 0 ? 0 : s.R_sum / s.T_stim - TARGET
  let total = 1
  for (const v of s.z) total += Math.abs(v)
  for (let i = 0; i < s.z.length; i++) {
    const q = Math.abs(E) * s.z[i] / total
    s.w[i] += q > 0 ? q * (1 - s.w[i]) : q * (1 + s.w[i])
  }
  s.z.fill(0); s.R_sum = 0; s.T_stim = 0
  return E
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
export function simulate(P, blocks, { h = SETTINGS.h, w0 = SETTINGS.w0,
    spread = SETTINGS.spread, density = SETTINGS.density } = {}, max_samples = 4000) {
  const steps = blocks.map(b => Math.round(b.length / h))
  const total = steps.reduce((a, b) => a + b, 0)
  const stride = Math.max(10, Math.ceil(total / max_samples))
  const n = Math.ceil(total / stride), N = SIDE * SIDE
  const run = { dt: h, stride, n, T: total * h, starts: [],
    R: new Float64Array(n), y: new Float64Array(n), p: new Float64Array(n),
    drive: new Float64Array(n), E: new Float64Array(n), use: new Float64Array(n),
    zm: new Float64Array(n), wm: new Float64Array(n), x: new Float32Array(n * N),
    z: new Float32Array(n * N), w: new Float32Array(n * N) }
  const s = rest(N, w0, density, seeded(0), spread)
  run.m = Float32Array.from(s.m)  // connectivity, fixed for the run
  let k = 0, E = 0

  blocks.forEach((block, b) => {
    run.starts.push(k * h)
    const input = stimulus(block, SIDE, seeded(b + 1))

    for (let j = 0; j < steps[b]; j++, k++) {
      const x = input(j * h), t = k * h
      const i = k % stride === 0 ? k / stride : -1
      if (i >= 0) record(run, i, s, x, 1 / P.W)
      const out = step(s, x, t, P, h)
      if (i >= 0) {
        run.y[i] = out.y; run.p[i] = out.p; run.drive[i] = out.drive
        run.E[i] = E; run.use[i] = out.use
      }
      if (closes(t, h, P)) E = consolidate(s)
    }
  })
  return run
}


/** Copy the pre-step state into sample i of a run; tags are scaled by `zscale` (1 / W). */
function record(run, i, s, x, zscale) {
  const N = x.length, at = i * N, z = s.z.map(v => v * zscale)
  run.R[i] = s.R
  run.x.set(x.map((v, j) => v * s.m[j]), at); run.z.set(z, at); run.w.set(s.w, at)
  run.zm[i] = mean(z); run.wm[i] = mean(s.w)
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
