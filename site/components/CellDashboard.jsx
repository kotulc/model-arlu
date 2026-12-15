/**
 * Dashboard of the current cell (the estimator): a protocol of stimuli with targets, rerun whole on
 * any change and played back on a neuron illustration, with state readouts and parameters in tabs.
 */
import { useMemo, useState } from 'react'
import { SIDE } from './arlu'
import { DEFAULTS, H, SETS, SETTINGS, shown, simulate } from './cell'
import { PRESETS, block } from './cell-presets'
import { Grid } from './charts'
import { ParamGroup, ProtocolEditor, STIMULI, STIMULUS, stimulus_bands } from './controls'
import { LAYOUT, NeuronArt } from './neuron'
import { Cards, Panel, Readout, Tabs, Transport, summary, usePlayer } from './player'
import { CSS } from './style'


const N = SIDE * SIDE, INITIAL = { ...DEFAULTS, ...SETTINGS }
const SPANS = [[10, '10 s'], [30, '30 s'], [60, '60 s'], [0, 'whole run']]

// Stimuli for a cell with targets: two sets replace the plain cycle
const PATTERNS = { ...STIMULI, and: 'AND: top, bottom, both in turn',
  xor: 'XOR: top, bottom, both in turn' }
delete PATTERNS.cycle
const COLUMNS = [['pattern', 'Stimulus', { options: PATTERNS }],
  ['target', 'Target', { min: 0, max: 1, step: 0.1 }], ['learn', 'Learn', { check: true }],
  ...STIMULUS.slice(1)]

// Slider specs: [key, [symbol, subscript], description, min, max, scale]
const GROUPS = [
  ['Cell', [
    ['eta', ['η'], 'learning rate (/s)', 0.05, 8, 'log'],
    ['rho', ['ρ'], 'rate of the usual error (/s)', 0.005, 1, 'log'],
    ['theta', ['θ'], 'surprise threshold', 0.5, 5]]],
  ['Run settings', [
    ['sigma', ['σ'], 'input noise', 0, 0.5],
    ['rest', ['T', '0'], 'target without stimulus', 0, 1]]],
]

// Ranges tested in the study of random traits
const RANDOM = { eta: [0.25, 4], rho: [0.01, 0.25], theta: [1.5, 3] }

const GUIDE = [
  ['Top', 'stimulus x with noise, one input per pixel'],
  ['Dendrites', 'weights w, purple when positive, orange when negative'],
  ['Soma', 'the estimate z (green) and its target T (faint). z is the weighted sum of the inputs '
    + 'plus a bias, squashed into range'],
  ['Axon end', 'surprise: 1 when the error is more than θ times the cell’s usual error'],
  ['Lesson', 'how much this step changes each weight: the error times the input, divided by the '
    + 'strength of all inputs, so weak and strong stimuli teach equally fast'],
  ['Error', 'target minus estimate; beyond the faint limit, in either direction, it is a surprise'],
  ['Learn', 'the gate set from outside. Without it the cell still answers and is surprised, but '
    + 'nothing changes, not even its usual error'],
  ['Traces and timeline', 'click to jump to that time; drag the ruler to zoom'],
]


/** A cell with random traits. */
function random_cell() {
  return Object.fromEntries(Object.entries(RANDOM).map(([k, [low, high]]) =>
    [k, +(low * (high / low) ** Math.random()).toPrecision(3)]))
}


/** Timeline bands; labels have the target, and say when the block only tests (no learning). */
function bands(blocks) {
  return stimulus_bands(blocks).map((band, i) => {
    const { pattern, target, learn } = blocks[i]
    const to = pattern === 'off' || SETS[pattern] ? '' : ` → ${target}`
    return { ...band, label: `${learn ? '' : 'test: '}${pattern}${to}` }
  })
}


export default function CellDashboard() {
  const [params, setParams] = useState(INITIAL)
  const [blocks, setBlocks] = useState(PRESETS[0].blocks)
  const [active, setActive] = useState(PRESETS[0].name)

  // Rerun the whole protocol whenever parameters or blocks change
  const { run, ms } = useMemo(() => {
    const start = performance.now()
    return { run: simulate(params, blocks, params), ms: performance.now() - start }
  }, [params, blocks])
  const player = usePlayer(run.n, H, 30, 4), { i } = player

  const edit = fn => { fn(); setActive(null) }
  const load = preset => {
    setParams({ ...INITIAL, ...preset.params })
    setBlocks(preset.blocks)
    setActive(preset.name)
    player.rewind()
  }
  const map = key => run[key].subarray(i * N, (i + 1) * N)

  const state = <>
    <Panel player={player} side={SIDE} name="c" title="lesson, change of each weight"
      color="var(--arlu-c)" values={map('c')} data={run.cm} lo={0} hi={0.01} top={0.01}
      note="trace: mean size" />
    <Panel player={player} side={SIDE} name="w" title="weights" color="var(--arlu-w)"
      values={map('w')} data={run.wm} lo={0} hi={0.05} top={0.05} note={summary(map('w'))} />
    <Panel player={player} name="e" title="error, surprise limit (faint)" color="var(--arlu-d)"
      data={run.e} lo={-1} hi={1} also={[run.limit, 'var(--arlu-v)', 'limit']} />
    <Panel player={player} name="b" title="bias, the sum without input" color="var(--arlu-u)"
      data={run.b} lo={-0.5} hi={1} />
  </>
  const parameters = <>
    {GROUPS.map(([title, specs]) => (
      <ParamGroup key={title} title={title} specs={specs} values={params}
        onChange={(k, v) => edit(() => setParams(p => ({ ...p, [k]: v })))} />
    ))}
    <div className="arlu-row">
      <button onClick={() => edit(() => setParams(INITIAL))}>Reset to defaults</button>
      <button onClick={() => edit(() => setParams(p => ({ ...p, ...random_cell() })))}>
        Random cell</button>
    </div>
  </>

  return (
    <div className="arlu">
      <style dangerouslySetInnerHTML={{ __html: CSS }} />
      <ProtocolEditor blocks={blocks} onChange={b => edit(() => setBlocks(b))} columns={COLUMNS}
        added={block('off', 20)} max={1200} note="the stimulus is on for “On” seconds every “Every”
          seconds; AND and XOR set their own targets." />
      <Transport player={player} bands={bands(blocks)} spans={SPANS} speeds={[0.5, 60]} unit="s"
        note={`simulated in ${ms.toFixed(0)} ms`} />
      <div className="arlu-main">
        <Figure run={run} player={player} blocks={blocks} rest={params.rest} />
        <Tabs tabs={{ State: state, Parameters: parameters }} />
      </div>
      <Cards guide={GUIDE} presets={PRESETS} active={active} onLoad={load} />
    </div>
  )
}


/** The neuron illustration with live overlays: input, weights, estimate, and surprise. */
function Figure({ run, player, blocks, rest }) {
  const { input, weights, soma, R, out } = LAYOUT, { i } = player, at = i * N
  const { pattern } = now(blocks, i * H, rest)
  return (
    <svg viewBox={`0 0 ${LAYOUT.width} ${LAYOUT.height}`} className="arlu-figure" role="img"
      aria-label="The cell: input at the top, weights, estimate, and surprise">
      <NeuronArt />
      <Grid x={weights.x} y={weights.y} size={weights.size} side={SIDE} base={false} max={0.05}
        values={run.w.subarray(at, at + N)} color="var(--arlu-w)" neg="var(--arlu-zneg)" />
      <rect x={weights.x - 3} y={weights.y - 3} width={weights.size + 6}
        height={weights.size + 6} rx="5" className="arlu-frame" />
      <text x={soma.cx} y={weights.y - 10} textAnchor="middle" className="arlu-label arlu-halo">
        w · weights</text>
      <g className="arlu-screen">
        <rect x={input.x - 4} y={input.y - 4} width={input.size + 8} height={input.size + 8}
          rx="6" />
        <Grid x={input.x} y={input.y} size={input.size} side={SIDE}
          values={run.x.subarray(at, at + N)} color="#fff" gap={1.5} />
      </g>
      <text x={soma.cx} y={input.y - 10} textAnchor="middle" className="arlu-label">
        x · <tspan className="arlu-value">{STIMULI[pattern ?? 'off']}</tspan>
      </text>
      <Readout box={R} data={run.z} color="var(--arlu-R)" player={player} max={1.05}
        also={[run.t, 'var(--arlu-v)']} label="z · estimate, target (faint)" />
      <Readout box={out} data={run.a} color="var(--arlu-y)" player={player} label="y · surprise" />
    </svg>
  )
}


/** Pattern and target at time t of the protocol. */
function now(blocks, t, rest) {
  let start = 0
  for (const b of blocks) {
    if (t < start + b.length || b === blocks.at(-1)) return shown(b, t - start, rest)
    start += b.length
  }
}
