/**
 * ARLU model, stimuli, and protocol runner for the browser: a port of arlu/model.py,
 * arlu/stimuli.py, and arlu/simulate.py.
 * Keep in step with the Python package; scripts/parity.py checks that both agree.
 */

export const DEFAULTS = {
  rho: 0.05, c_a: 0.5, c_p: 0.1,
  eta_h: 1.0, lambda_h: 0.02,
  eta_z: 0.005, lambda_z: 0.1,
  eta_w: 0.05, lambda_w: 0.0001, p: 2.0,
  tau_y: 0.1, theta: 0.1, gain: 1.0, w0: 0.01,
}

export const PATTERNS = ['off', 'flash', 'loom', 'bar', 'dot', 'noise', 'cycle']
export const CYCLE = ['flash', 'loom', 'bar', 'dot', 'noise']  // order used by 'cycle'
export const SIDE = 10
const NOISE_FRAME = 0.1  // seconds between noise refreshes


/** Fully resourced, silent neuron with small initial weights. */
export function rest(n, P) {
  return { R: 1, y: 0, h: new Float64Array(n), z: new Float64Array(n),
    w: new Float64Array(n).fill(P.w0) }
}


/** Net synaptic drive: sum of effective weights times input. */
export function drive(s, x) {
  let u = 0
  for (let i = 0; i < x.length; i++) u += (s.w[i] + s.z[i]) * Math.exp(-s.h[i]) * x[i]
  return u
}


/** Advance one forward-Euler step in place; returns the cost terms and drive used. */
export function step(s, x, P, dt) {
  const { R, y } = s
  const u = drive(s, x)
  const gate_h = P.eta_h * (1 - R), gate_z = P.eta_z * R * y, gate_w = P.eta_w * R ** P.p

  // Per-synapse rates from the previous state, applied immediately per synapse
  let C = 0
  for (let i = 0; i < x.length; i++) {
    const dh = gate_h * x[i] - P.lambda_h * s.h[i]
    const dz = gate_z * x[i] - P.lambda_z * s.z[i]
    const dw = gate_w * s.z[i] - P.lambda_w * s.w[i]
    C += Math.abs(dh) + Math.abs(dz) + Math.abs(dw)
    s.h[i] = Math.max(s.h[i] + dt * dh, 0)
    s.z[i] = Math.max(s.z[i] + dt * dz, 0)
    s.w[i] = Math.max(s.w[i] + dt * dw, 0)
  }

  // Neuron-level resource and activation updates
  C /= x.length  // mean per synapse, so cost is independent of input count
  const use = R * (P.c_a * y + P.c_p * C)
  const target = Math.tanh(P.gain * Math.max(u - P.theta, 0))
  s.R = clamp(R + dt * (P.rho * (1 - R) - use))
  s.y = clamp(y + dt * (target - y) / P.tau_y)

  return { C, use, u }
}


/** Phase in [0, 1) within the current presentation, or null between presentations. */
export function phase_at(t, duration, period) {
  if (t < 0 || t % period >= duration) return null
  return (t % period) / duration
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
export function pattern_at(pattern, t, period) {
  if (pattern !== 'cycle') return pattern
  return CYCLE[Math.floor(t / period) % CYCLE.length]
}


/** Stimulus source for one block, with its own noise clock; call input(t) once per step. */
export function stimulus(cfg, side = SIDE, random = Math.random) {
  let noise = null, last = -Infinity
  const blank = new Float64Array(side * side)

  return function input(t) {
    const phase = phase_at(t, cfg.duration, cfg.period)
    const pattern = pattern_at(cfg.pattern, t, cfg.period)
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
 * Blocks are {pattern, length, duration, period, amplitude} in seconds. Records the
 * pre-step state every `stride` steps, with stride grown so at most `max_samples` are kept.
 */
export function simulate(P, blocks, dt = 0.01, max_samples = 4000) {
  const steps = blocks.map(b => Math.round(b.length / dt))
  const total = steps.reduce((a, b) => a + b, 0)
  const stride = Math.max(10, Math.ceil(total / max_samples))
  const n = Math.ceil(total / stride), N = SIDE * SIDE
  const run = { dt, stride, n, T: total * dt, starts: [],
    R: new Float64Array(n), y: new Float64Array(n), u: new Float64Array(n),
    use: new Float64Array(n), hm: new Float64Array(n), zm: new Float64Array(n),
    wm: new Float64Array(n), x: new Float32Array(n * N), h: new Float32Array(n * N),
    z: new Float32Array(n * N), w: new Float32Array(n * N) }
  const s = rest(N, P)
  let k = 0

  blocks.forEach((block, b) => {
    run.starts.push(k * dt)
    const input = stimulus(block, SIDE, seeded(b + 1))

    for (let j = 0; j < steps[b]; j++, k++) {
      const x = input(j * dt)
      const i = k % stride === 0 ? k / stride : -1
      if (i >= 0) record(run, i, s, x)
      const out = step(s, x, P, dt)
      if (i >= 0) { run.u[i] = out.u; run.use[i] = out.use }
    }
  })
  return run
}


/** Copy the pre-step state into sample i of a run. */
function record(run, i, s, x) {
  const N = x.length, at = i * N
  run.R[i] = s.R; run.y[i] = s.y
  run.x.set(x, at); run.h.set(s.h, at); run.z.set(s.z, at); run.w.set(s.w, at)
  run.hm[i] = mean(s.h); run.zm[i] = mean(s.z); run.wm[i] = mean(s.w)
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


function clamp(v) { return Math.min(Math.max(v, 0), 1) }
function mean(a) { let m = 0; for (const v of a) m += v; return m / a.length }
