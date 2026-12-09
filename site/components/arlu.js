/**
 * ARLU model v3 (continuous baseline), stimuli, and protocol runner for the browser: a port of
 * arlu/model.py, arlu/stimuli.py, and arlu/simulate.py.
 * Keep in step with the Python package; scripts/parity.py checks that both agree.
 */

export const DEFAULTS = { rho: 0.05, c_a: 0.1, tau: 3.0, beta: 0.05, b: 0.25, lam: 3e-3, kappa: 1e-4 }
// Execution settings, not model parameters: timestep, initial weights drawn uniformly from
// w0 / density ± spread, connection density
export const SETTINGS = { h: 0.01, w0: 0.0, spread: 1.0, density: 1.0 }
export const THRESHOLD = 1.0  // activation threshold: the unit of drive

export const PATTERNS = ['off', 'flash', 'top', 'bottom', 'loom', 'bar', 'dot', 'noise', 'cycle']
export const CYCLE = ['flash', 'loom', 'bar', 'dot', 'noise']  // order used by 'cycle'
export const SIDE = 10
const NOISE_FRAME = 0.1  // seconds between noise refreshes


/**
 * Fully resourced neuron: weights uniform in w0 / density ± spread, so a pattern's starting
 * drive does not depend on connectivity; the starting weights are also the resting weights w0.
 * Connections kept with probability density; silent, with a full bias resource v.
 */
export function rest(n, w0, density = 1, random = Math.random, spread = 0) {
  const m = new Float64Array(n).map(() => (density >= 1 || random() < density ? 1 : 0))
  const mean = w0 / density, draw = () => mean + spread * (2 * random() - 1)
  const w = spread > 0 ? new Float64Array(n).map(draw) : new Float64Array(n).fill(mean)
  return { R: 1, v: 1, y: 0, w, w0: Float64Array.from(w), m, u: new Float64Array(n).fill(1) }
}


/**
 * Advance one step in place; returns the snapshot used. Rates are read from the start-of-step
 * state: u and v move by exact exponential steps, R and weights by Euler; the
 * firing latch takes the activation used.
 */
export function step(s, x, t, P, h) {
  const n = x.length, R = s.R
  let sum = 0, norm = 0, fresh = 0, count = 0
  for (let i = 0; i < n; i++) {
    if (!s.m[i]) continue
    const xu = x[i] * s.u[i]
    sum += s.w[i] * xu; norm += x[i] * x[i]
    if (x[i] > 0) { fresh += xu; count++ }
  }
  // Bias: an always-on input of weight b with resource v. Hysteresis: on at the threshold,
  // held on until the drive falls below threshold - beta
  const d = sum + P.b * s.v, y = d >= (s.y ? THRESHOLD - P.beta : THRESHOLD) ? 1 : 0, err = R - d
  const sbar = count ? fresh / count : 0  // freshness: mean effective input that is on
  for (let i = 0; i < n; i++) {
    const mx = s.m[i] * x[i], a = mx * s.u[i], w = s.w[i], w0 = s.w0[i]
    // Learning: normalized delta rule toward the target, paced by own effective input
    if (norm > 0) s.w[i] += a * err / (P.tau * norm) * h

    // Heterosynaptic forgetting: while the cell fires to input, unused synapses relax to rest
    if (y && count && s.m[i] && !(x[i] > 0)) s.w[i] += P.lam * (w0 - w) * h

    // Consolidation: resting weights slowly track the weights
    s.w0[i] += s.m[i] * P.kappa * (w - w0) * h

    // Short-term depression: firing drains the synapses whose input is on
    const k = P.rho + P.c_a * mx * y, ue = P.rho / k
    s.u[i] = ue + (s.u[i] - ue) * Math.exp(-k * h)
  }

  // Bias resource: depressed like a synapse whose input is always on
  const k = P.rho + P.c_a * y, ve = P.rho / k
  s.v = ve + (s.v - ve) * Math.exp(-k * h)

  // Target: relaxes toward 1 + freshness, drained in proportion to firing
  s.R = R + (P.rho * (1 + sbar - R) - P.c_a * y * R) * h
  s.y = y
  return { y, d }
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

  if (pattern === 'top' || pattern === 'bottom') return (row < side / 2) === (pattern === 'top')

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
  const series = () => new Float64Array(n), maps = () => new Float32Array(n * N)
  const run = { dt: h, stride, n, T: total * h, starts: [],
    R: series(), v: series(), y: series(), yr: series(), d: series(),
    wm: series(), cm: series(), um: series(),
    x: maps(), w: maps(), c: maps(), u: maps() }
  const s = rest(N, w0, density, seeded(0), spread)
  run.m = Float32Array.from(s.m)  // connectivity, fixed for the run
  let k = 0

  blocks.forEach((block, b) => {
    run.starts.push(k * h)
    const input = stimulus(block, SIDE, seeded(b + 1))

    for (let j = 0; j < steps[b]; j++, k++) {
      const x = input(j * h), i = k % stride === 0 ? k / stride : -1
      if (i >= 0) record(run, i, s, x, P)
      const out = step(s, x, k * h, P, h)
      if (i >= 0) { run.y[i] = out.y; run.d[i] = out.d }
      run.yr[Math.floor(k / stride)] += out.y / stride  // firing rate over the sample
    }
  })
  return run
}


/** Copy the pre-step state into sample i of a run, with means over connected synapses. */
function record(run, i, s, x, P) {
  const at = i * x.length
  run.R[i] = s.R; run.v[i] = s.v
  run.x.set(x.map((v, j) => v * s.m[j]), at)
  run.w.set(s.w, at); run.u.set(s.u, at)
  run.wm[i] = mean(s.w, s.m); run.um[i] = mean(s.u, s.m)

  // Credit: each synapse's learning signal, effective input times error R - d
  let d = P.b * s.v
  for (let j = 0; j < x.length; j++) d += s.m[j] * s.w[j] * s.u[j] * x[j]
  const c = x.map((v, j) => s.m[j] * v * s.u[j] * (s.R - d))
  run.c.set(c, at); run.cm[i] = mean(c, s.m)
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


/** Mean of values where mask m is set (0 if none). */
function mean(a, m) {
  let sum = 0, n = 0
  a.forEach((v, j) => { if (m[j]) { sum += v; n++ } })
  return n ? sum / n : 0
}
