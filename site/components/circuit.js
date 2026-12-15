/**
 * Random circuits and populations of them, on plain inputs. A circuit learns as in arlu/circuit.py;
 * scripts/parity.py checks it. Traits and who stays are drawn as in the earlier scripts/crowd.py.
 */
import { PUZZLES, inputs, stream } from './puzzles.js'
import { normal, seeded } from './random.js'


// Ranges the traits are drawn from; `eta` and `scale` on a log scale, `size` and `far` whole numbers
export const BOUNDS = { size: [12, 12], eta: [0.35, 1], scale: [0.2, 1], tol: [0.2, 0.4],
  recall: [0.5, 1], far: [6, 6] }
export const SIZE = 12, R = 1.1  // most cells in a circuit; outputs are squashed into -R to R
const FAINT = 0.02, YOUNG = 1000, USE = 0.005, QUICK = 0.01, RENEW = 250  // as in circuit.py
const PASSES = 4, RATE = 0.002, LOG = ['eta', 'scale'], WHOLE = ['size', 'far']
const TESTS = 32, LENGTH = 40, SKIP = 5  // of the test: sequences, their length, unscored steps
export const EVERY = 300, GRACE = 1500  // steps between selections; before a recruit may answer

// Who stays: how many members to prune to, and whether the worst then restarts
export const STRATEGIES = { all: ['Keep all', Infinity, false], four: ['Prune to 4', 4, false],
  one: ['Prune to 1', 1, false], recruit: ['Prune to 8, then recruit', 8, true] }


/** Random traits within BOUNDS. */
export function draw_traits(random) {
  return Object.fromEntries(Object.entries(BOUNDS).map(([name, [low, high]]) => {
    const u = random()
    if (WHOLE.includes(name)) return [name, Math.floor(low + (high - low + 1) * u)]
    return [name, LOG.includes(name) ? low * (high / low) ** u : low + (high - low) * u]
  }))
}


/** A new circuit on C inputs with the given traits; wiring, weights, signs, and delays at random.
 * Each cell reads, in order: the inputs, the last inputs, the last outputs, the other cells now. */
export function create(C, traits, random) {
  const T = traits.size, n = 2 * C + 2 * T
  const c = { C, T, n, traits, w: new Float64Array(T * n), mask: new Uint8Array(T * n),
    b: new Float64Array(T), ear: new Float64Array(T), delay: new Int32Array(T) }
  restart(c)
  for (let j = 0; j < T; j++) sprout(c, j, random)
  return c
}


/** Cell j of a circuit starts anew. */
function sprout(c, j, random) {
  const { C, T, n, traits } = c, recall = !j || random() < traits.recall
  for (let i = 0; i < n; i++) {
    c.mask[j * n + i] = i < C || (i < 2 * C + T ? recall : i !== 2 * C + T + j) ? 1 : 0
  }
  const reads = c.mask.subarray(j * n, (j + 1) * n).reduce((a, b) => a + b, 0)
  for (let i = 0; i < n; i++) {
    c.w[j * n + i] = c.mask[j * n + i] * normal(random) * traits.scale / Math.sqrt(reads)
  }
  c.b[j] = 0
  c.ear[j] = random() < 0.5 ? -1 : 1
  c.delay[j] = j ? Math.min(Math.floor(1 - Math.log2(Math.max(random(), 1e-9))), traits.far) : 0
  c.use[j] = 0
  c.born[j] = c.age
  c.history.push({ j, age: c.age, delay: c.delay[j] })
}


/** The old hidden cell that the output uses least starts anew, unread at first. */
function renew(c, random) {
  let least = 0
  for (let j = 1; j < c.T; j++) {
    if (c.age - c.born[j] > YOUNG && (!least || c.use[j] < c.use[least])) least = j
  }
  if (!least) return
  sprout(c, least, random)
  for (let k = 0; k < c.T; k++) {
    c.w[k * c.n + 2 * c.C + least] = 0
    c.w[k * c.n + 2 * c.C + c.T + least] = 0
  }
}


/** A circuit with no memory and no errors seen yet. */
export function restart(c) {
  return Object.assign(c, { memory: new Float64Array(c.C + c.T), past: [], error: 0, quick: 1,
    age: 0, use: new Float64Array(c.T), born: new Int32Array(c.T), history: [] })
}


/** Outputs z of every cell for inputs x and a memory, and all that was read. */
export function settle(c, x, memory) {
  const { C, T, n, w, b } = c, still = new Float64Array(T), read = new Float64Array(n)
  read.set(x); read.set(memory, C)
  const now = read.subarray(2 * C + T)
  for (let j = 0; j < T; j++) {
    still[j] = b[j]
    for (let i = 0; i < 2 * C + T; i++) still[j] += w[j * n + i] * read[i]
  }
  let z = new Float64Array(T)
  for (let p = 0; p < PASSES; p++) {
    now.set(z)
    z = still.map((sum, j) => {
      for (let i = 0; i < T; i++) sum += w[j * n + 2 * C + T + i] * now[i]
      return R * Math.tanh(sum / R)
    })
  }
  return { z, read }
}


/** Answer inputs x, then learn from the truth. Returns the outputs from before learning. With a
 * generator, cells are renewed while the circuit is wrong (circuit.py now waits until it is stuck). */
export function learn(c, x, truth, random = null) {
  const { z, read } = settle(c, x, c.memory), { tol, far } = c.traits
  const now = c.w.slice(2 * c.C + c.T, c.n), last = c.w.slice(2 * c.C, 2 * c.C + c.T)
  const miss = truth - z[0], wrong = Math.abs(miss) >= tol, e = wrong ? miss : 0
  c.error += RATE * (miss * miss - c.error)
  c.quick += QUICK * (miss * miss - c.quick)
  c.age++

  // Cells with a delay correct an earlier step; then all correct the present one
  const lesson = { z, read, size: new Float64Array(c.T) }
  for (let j = 0; j < c.T; j++) {
    lesson.size[j] = 1
    for (let i = 0; i < c.n; i++) lesson.size[j] += c.mask[j * c.n + i] * read[i] * read[i]
  }
  if (wrong) {
    correct(c, lesson, 0, e)
    for (let j = 1; j < c.T; j++) {
      // Heard with the sign of the output's weight on what the cell did then, if there is one
      const d = c.delay[j], old = c.past[d - 1]
      const hear = w => e * (Math.abs(w) > FAINT ? Math.sign(w) : c.ear[j])
      if (old && c.age - c.born[j] > d) {
        correct(c, old, j, (1 - (old.z[j] / R) ** 2) * hear(d === 1 ? last[j] : 0))
      }
      correct(c, lesson, j, (1 - (z[j] / R) ** 2) * hear(now[j]))
    }
  }
  c.past = [lesson, ...c.past].slice(0, far)

  // Remember the step, with the truth in place of a wrong answer
  c.memory.set(x); c.memory.set(z, c.C)
  if (wrong) c.memory[c.C] = truth

  for (let j = 0; j < c.T; j++) {
    c.use[j] += USE * ((Math.abs(now[j]) + Math.abs(last[j])) * Math.abs(z[j]) - c.use[j])
  }
  if (random && c.age % RENEW === 0 && c.quick > tol ** 2) renew(c, random)
  return z
}


/** Cell j moves its output in a lesson by `push`: normalized LMS. */
function correct(c, lesson, j, push) {
  const g = c.traits.eta * push / lesson.size[j], at = j * c.n
  for (let i = 0; i < c.n; i++) c.w[at + i] += g * lesson.read[i] * c.mask[at + i]
  c.b[j] += g
}


/** Recent squared error, corrected for a short life. */
export function score(c) { return c.age ? c.error / (1 - (1 - RATE) ** c.age) : 1 }


/** Whether a circuit, learning off, answers every noiseless test sequence of a puzzle right. */
export function solves(c, puzzle, random) {
  for (let s = 0; s < TESTS; s++) {
    const next = stream(puzzle, c.C, random), memory = new Float64Array(c.C + c.T)
    for (let t = 0; t < LENGTH; t++) {
      const { x, truth } = next(), { z } = settle(c, x, memory)
      if (t >= SKIP && Math.abs(z[0] - truth) >= 0.5) return false
      memory.set(x); memory.set(z, c.C)
    }
  }
  return true
}


/**
 * Run a population through phases {puzzle, length} from birth; one circuit is a population of one.
 * All members learn from every step; the one with the least recent error answers. Records every step
 * (`z` holds SIZE outputs per member) and the weights every `stride` steps; `lives` has the circuits
 * of each slot in turn, with the step each was born; `tests` has one result per phase.
 */
export function simulate(phases, { members = 1, strategy = 'all', sigma = 0.1, seed = 0,
    traits = null } = {}) {
  const C = Math.max(...phases.map(p => inputs(p.puzzle).length)), M = members
  const n = phases.reduce((a, p) => a + p.length, 0), stride = Math.max(10, Math.ceil(n / 400))
  const random = seeded(1000 * seed + 7), [, keep, recruits] = STRATEGIES[strategy]
  const series = (k = 1) => new Float32Array(n * k), W = SIZE * (2 * C + 2 * SIZE)
  const run = { phases, C, M, n, stride, x: series(C), truth: series(), answer: series(),
    right: series(), error: series(), z: series(M * SIZE), score: series(M), live: series(),
    best: series(), lead: new Uint8Array(n), alive: new Uint8Array(n * M),
    w: new Float32Array(Math.ceil(n / stride) * M * W), W, tests: [] }
  const birth = () => create(C, traits ?? draw_traits(random), random)
  const crowd = Array.from({ length: M }, birth), alive = crowd.map(() => true)
  run.lives = crowd.map(c => [{ from: 0, circuit: c }])
  let t = 0

  for (const { puzzle, length } of phases) {
    const next = stream(puzzle, C, random)
    for (let k = 0; k < length; k++, t++) {
      const { x, truth } = next(), noisy = x.map(v => v + sigma * normal(random))
      const lead = leader(crowd, alive)
      if (t % stride === 0) crowd.forEach((c, m) => pack(c, run.w, (t / stride * M + m) * W))
      run.x.set(noisy, t * C); run.truth[t] = truth; run.lead[t] = lead

      crowd.forEach((c, m) => {
        run.alive[t * M + m] = alive[m] ? 1 : 0
        if (alive[m]) run.z.set(learn(c, noisy, truth, random), (t * M + m) * SIZE)
        run.score[t * M + m] = score(c)
      })
      run.answer[t] = run.z[(t * M + lead) * SIZE]
      run.error[t] = truth - run.answer[t]
      run.best[t] = score(crowd[lead])
      run.live[t] = alive.filter(Boolean).length

      // Selection: drop the worst, or restart it once few enough are left
      if ((t + 1) % EVERY) continue
      if (run.live[t] > keep) alive[worst(crowd, alive, 0)] = false
      else if (recruits && crowd.filter((c, m) => alive[m] && c.age > GRACE).length > 1) {
        const m = worst(crowd, alive, GRACE)
        crowd[m] = birth()
        run.lives[m].push({ from: t + 1, circuit: crowd[m] })
      }
    }
    const lead = leader(crowd, alive), passed = crowd.map((c, m) => alive[m]
      && solves(c, puzzle, seeded(seed + 99)))
    run.tests.push({ at: t, puzzle, lead, solved: passed[lead],
      count: passed.filter(Boolean).length })
  }

  // Share of the last 100 answers that were right
  for (let i = 0, sum = 0; i < n; i++) {
    sum += Math.abs(run.error[i]) < 0.5
    if (i >= 100) sum -= Math.abs(run.error[i - 100]) < 0.5
    run.right[i] = sum / Math.min(i + 1, 100)
  }
  return run
}


/** The living member with the least recent error, past its grace period if any is. */
function leader(crowd, alive) {
  const key = crowd.map((c, m) => alive[m] ? score(c) + (c.age <= GRACE ? 1e6 : 0) : Infinity)
  return key.indexOf(Math.min(...key))
}


/** The living member older than `grace` steps with the most recent error. */
function worst(crowd, alive, grace) {
  const key = crowd.map((c, m) => alive[m] && c.age > grace ? score(c) : -1)
  return key.indexOf(Math.max(...key))
}


/** Copy a circuit's weights into `out`, laid out as for SIZE cells. */
function pack(c, out, at) {
  const wide = 2 * c.C + 2 * SIZE
  for (let j = 0; j < c.T; j++) {
    for (let i = 0; i < c.n; i++) {
      out[at + j * wide + (i < 2 * c.C + c.T ? i : i + SIZE - c.T)] = c.w[j * c.n + i]
    }
  }
}


/** Puzzle names with labels, for menus. */
export const MENU = Object.fromEntries(Object.entries(PUZZLES).map(([k, [label]]) => [k, label]))
