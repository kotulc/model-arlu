/**
 * Dashboard of the v3 neuron (archived). Any parameter or protocol change reruns the whole protocol
 * from rest; playback then animates the stored run on a neuron illustration, with state readouts
 * and parameter sliders in tabs beside it.
 */
import { useMemo, useState } from 'react'
import { DEFAULTS, SETTINGS, SIDE, THRESHOLD, pattern_at, simulate } from './arlu'
import { Grid, fmt } from './charts'
import { ParamGroup, ProtocolEditor, STIMULI, stimulus_bands } from './controls'
import { LAYOUT, NeuronArt } from './neuron'
import { Cards, Panel, Readout, Tabs, Transport, summary, usePlayer } from './player'
import { CSS } from './style'
import { PRESETS, block } from './v3-presets'


const N = SIDE * SIDE
// Trace windows: seconds shown around the playhead when not zoomed; 0 shows the whole run
const SPANS = [[30, '30 s'], [60, '60 s'], [300, '5 min'], [0, 'whole run']]

const B_MAX = 1.2  // cap on the bias: above 1 a cell is a pacemaker; higher, deaf to repeats

// Slider specs: [key, [symbol, subscript], description, min, max, scale]
const GROUPS = [
  ['Depression u, target R', [
    ['rho', ['ρ'], 'recovery and relaxation rate', 0.001, 1, 'log'],
    ['c_a', ['c', 'a'], 'depression rate while firing', 0.001, 2, 'log']]],
  ['Learning and firing', [
    ['tau', ['τ'], 'learning time (s)', 0.2, 50, 'log'],
    ['beta', ['β'], 'hysteresis: firing stops below 1 − β', 0.005, 0.5, 'log'],
    ['b', ['b'], 'background bias (above 1: pacemaker)', 0, B_MAX],
    ['lam', ['λ'], 'forgetting of unused synapses (/s)', 1e-5, 1e-1, 'log'],
    ['kappa', ['κ'], 'consolidation of resting weights (/s)', 1e-6, 1e-2, 'log']]],
  ['Initial state (run settings)', [
    ['w0', ['w', '0'], 'initial weight (÷ density)', -1, 1],
    ['spread', ['±'], 'initial spread (uniform w₀ ± s)', 0, 1],
    ['density', ['m'], 'connection density', 0.05, 1]]],
]

// Intrinsic parameters a random cell draws, log-uniform within ×/÷ SPREAD of the defaults; the
// bias is log-uniform in [B_MIN, B_MAX], so about one cell in eleven is a pacemaker
const RANDOM = ['rho', 'c_a', 'tau', 'beta', 'lam', 'kappa'], SPREAD = 2, B_MIN = 1 / 6


/** Draw a random cell: each RANDOM parameter log-uniform around its default, and a bias. */
function random_cell() {
  const cell = RANDOM.map(k => [k, DEFAULTS[k] * SPREAD ** (2 * Math.random() - 1)])
  return { ...Object.fromEntries(cell), b: B_MIN * (B_MAX / B_MIN) ** Math.random() }
}


const INITIAL = { ...DEFAULTS, w0: SETTINGS.w0, spread: SETTINGS.spread,
  density: SETTINGS.density }

// State panels, one per figure row, plotted over [lo, hi]; `also` is a second, faint series and
// `mark` a dotted reference level
const PANELS = [
  { name: 'u', title: 'synaptic resources, bias resource v (faint)', maps: 'u', mean: 'um',
    also: 'v', lo: 0, hi: 1 },
  { name: 'w', title: 'weights', maps: 'w', mean: 'wm', lo: -1, hi: 1 },
  { name: 'c', title: 'credit xᵢuᵢ(R − d)', maps: 'c', mean: 'cm', lo: -2, hi: 2 },
  { name: 'd', title: 'drive, target R (faint), threshold (dotted)', mean: 'd', also: 'R',
    mark: THRESHOLD, lo: -1, hi: 3 },
]


const GUIDE = [
  ['Top', 'stimulus x, one synapse per pixel'],
  ['Dendrites', 'weights w per synapse, purple when excitatory, orange when inhibitory'],
  ['Soma', 'target drive R: relaxes toward 1 plus the freshness of the input, and is drained by '
    + 'firing'],
  ['Axon end', 'firing rate. The cell starts firing when the drive d = Σ wᵢuᵢxᵢ + bv reaches 1 and '
    + 'stops when it falls below 1 − β'],
  ['Bias b', 'an always-on input with its own resource v, depressed by firing like any synapse. '
    + 'Above 1 the cell fires on its own, a pacemaker'],
  ['Synaptic resources u', 'depressed while the cell fires and their input is on. Depression ends '
    + 'each firing episode and recovery starts the next, so steady input fires in a rhythm'],
  ['Credit c', 'each synapse’s learning signal, its effective input times the error R − d'],
  ['Weights', 'follow the credit at rate 1/τ. While the cell fires to other input they relax toward '
    + 'resting weights at rate λ, which track the weights at rate κ'],
  ['Traces and timeline', 'click to jump to that time; drag the ruler to zoom'],
]


export default function V3Dashboard() {
  const [params, setParams] = useState(INITIAL)
  const [blocks, setBlocks] = useState(PRESETS[0].blocks)
  const [active, setActive] = useState(PRESETS[0].name)

  // Rerun the whole protocol whenever parameters or blocks change
  const { run, ms } = useMemo(() => {
    const start = performance.now()
    const { w0, spread, density } = params
    const run = simulate(params, blocks, { w0, spread, density })
    return { run, ms: performance.now() - start }
  }, [params, blocks])
  const player = usePlayer(run.n, run.dt * run.stride, 60, 10), { i } = player

  const edit = fn => { fn(); setActive(null) }
  const load = preset => {
    setParams({ ...INITIAL, ...preset.params })
    setBlocks(preset.blocks)
    setActive(preset.name)
    player.rewind()
  }
  const map = key => run[key].subarray(i * N, (i + 1) * N)

  const state = PANELS.map(({ name, title, maps, mean, also, mark, lo, hi }) => (
    <Panel key={name} {...{ name, title, mark, lo, hi, player }} color={`var(--arlu-${name})`}
      side={maps ? SIDE : 1} values={maps && map(maps)} data={run[mean]}
      also={also && [run[also], `var(--arlu-${also})`, also]}
      note={maps && summary(map(maps), run.m)} />
  ))
  const parameters = <>
    {GROUPS.map(([title, specs]) => (
      <ParamGroup key={title} title={title} specs={specs} values={params}
        onChange={(k, v) => edit(() => setParams(p => ({ ...p, [k]: v })))} />
    ))}
    <div className="arlu-row">
      <button onClick={() => load(PRESETS[0])}>Reset to defaults</button>
      <button onClick={() => edit(() => setParams(p => ({ ...p, ...random_cell() })))}>
        Random cell</button>
    </div>
  </>

  return (
    <div className="arlu">
      <style dangerouslySetInnerHTML={{ __html: CSS }} />
      <ProtocolEditor blocks={blocks} onChange={b => edit(() => setBlocks(b))}
        added={block('off', 100)} note="stimulus shown for “On” seconds every “Every” seconds,
          starting “Offset” seconds into the block; Cycle advances to the next stimulus each time." />
      <Transport player={player} bands={stimulus_bands(blocks)} spans={SPANS} speeds={[1, 300]}
        unit="s" note={`simulated in ${ms.toFixed(0)} ms`} />
      <div className="arlu-main">
        <Figure run={run} player={player} blocks={blocks} />
        <Tabs tabs={{ State: state, Parameters: parameters }} />
      </div>
      <Cards guide={GUIDE} presets={PRESETS} active={active} onLoad={load} />
    </div>
  )
}


/** The neuron illustration with live overlays: input, weights, and R and y over `range`. */
function Figure({ run, player, blocks }) {
  const { input, weights, soma, R, out } = LAYOUT, { i, range: [a, b], sample: dt } = player
  const at = i * N, weights_now = run.w.subarray(at, at + N)

  return (
    <svg viewBox={`0 0 ${LAYOUT.width} ${LAYOUT.height}`} className="arlu-figure" role="img"
      aria-label={`Neuron at ${(i * dt).toFixed(1)} s: resources ${fmt(run.R[i])}, `
        + `activation ${fmt(run.y[i])}`}>
      <NeuronArt />

      {/* Weights laid over the dendritic arbor they belong to */}
      <Grid x={weights.x} y={weights.y} size={weights.size} side={SIDE} base={false}
        values={weights_now} color="var(--arlu-w)" neg="var(--arlu-zneg)" />
      <rect x={weights.x - 3} y={weights.y - 3} width={weights.size + 6}
        height={weights.size + 6} rx="5" className="arlu-frame" />
      <text x={soma.cx} y={weights.y - 10} textAnchor="middle" className="arlu-label arlu-halo">
        w · weights <tspan className="arlu-value">{summary(weights_now, run.m)}</tspan>
      </text>

      {/* Input: the stimulus screen above the dendrites */}
      <g className="arlu-screen">
        <rect x={input.x - 4} y={input.y - 4} width={input.size + 8} height={input.size + 8}
          rx="6" />
        <Grid x={input.x} y={input.y} size={input.size} side={SIDE}
          values={run.x.subarray(at, at + N)} color="#fff" gap={1.5} />
      </g>
      <text x={soma.cx} y={input.y - 10} textAnchor="middle" className="arlu-label">
        x · <tspan className="arlu-value">{stimulus_label(blocks, i * dt)}</tspan>
      </text>

      {/* Soma: available resources, overlaid on the cell body */}
      <Readout box={R} data={run.R} color="var(--arlu-R)" player={player} max={3}
        label="R · target drive" />

      {/* Output: activation at the axon terminals */}
      <Readout box={out} data={run.yr} color="var(--arlu-y)" player={player}
        label="y · firing rate" />
      <text x={out.x - 6} y={out.y + out.h + 22} className="arlu-axis">{fmt(a * dt)} s</text>
      <text x={out.x + out.w + 6} y={out.y + out.h + 22} textAnchor="end" className="arlu-axis">
        {fmt(Math.min(b, run.n) * dt)} s
      </text>
      <text x={out.x + out.w / 2} y={out.y + out.h + 22} textAnchor="middle" className="arlu-axis">
        drive d {fmt(run.d[i])} · target R {fmt(run.R[i])} · threshold 1
      </text>
    </svg>
  )
}


/** Stimulus shown at time t, e.g. "Flash (whole field)" or "Cycle: loom". */
function stimulus_label(blocks, t) {
  let start = 0
  for (const b of blocks) {
    if (t < start + b.length || b === blocks.at(-1)) {
      if (b.pattern !== 'cycle') return STIMULI[b.pattern]
      return `Cycle: ${pattern_at('cycle', t - start, b.period, b.onset)}`
    }
    start += b.length
  }
  return ''
}
