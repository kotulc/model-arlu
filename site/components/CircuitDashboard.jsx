/**
 * Dashboard of one random circuit learning puzzles: any change reruns it from birth; playback shows
 * its wiring and outputs, with state readouts and traits in tabs.
 */
import { useMemo, useState } from 'react'
import { MENU, SIZE, draw_traits, simulate } from './circuit'
import { PRESETS, phase } from './circuit-presets'
import { ParamGroup, ProtocolEditor } from './controls'
import { Cards, Panel, Readout, Tabs, Transport, usePlayer, useRun } from './player'
import { seeded } from './random'
import { CSS } from './style'
import { Wiring, living } from './Wiring'


export const SPANS = [[50, '50 steps'], [200, '200 steps'], [1000, '1,000 steps'], [0, 'whole run']]
const COLUMNS = [['puzzle', 'Puzzle', { options: MENU }],
  ['length', 'Length (steps)', { min: 100, max: 20000, step: 100 }]]
const MOST = 40000  // steps per run

// Slider specs: wider than the bounds random circuits are drawn from, which are in parentheses
const GROUPS = [
  ['Traits', [
    ['size', ['n'], 'cells (12)', 1, SIZE],
    ['eta', ['η'], 'learning (0.35–1)', 0.05, 4, 'log'],
    ['scale', ['s'], 'first weights (0.2–1)', 0.05, 3, 'log'],
    ['tol', ['τ'], 'ignored error (0.2–0.4)', 0, 0.9],
    ['recall', ['m'], 'with memory (0.5–1)', 0, 1],
    ['far', ['d'], 'longest delay (6)', 1, 8]]],
  ['Run settings', [['sigma', ['σ'], 'input noise', 0, 0.5]]],
]
const WHOLE = ['size', 'far']

const GUIDE = [
  ['Circles', 'inputs and cells, purple at +1, orange at −1. Click a cell to see all its connections '
    + 'and its traces; otherwise weak ones are hidden'],
  ['Lines', 'weights, purple when positive, orange when negative, thicker when stronger. Dashed ones '
    + 'carry the last step: the circuit’s memory'],
  ['−1, −2, …', 'the delay of a cell: besides the present step, it corrects what it did that many '
    + 'steps ago'],
  ['out', 'the only cell with a target. The others hear its error, reversed where the output’s weight '
    + 'on them is negative'],
  ['A new number', 'a renewal: every 250 steps, while the circuit is still wrong, the cell the output '
    + 'uses least starts anew'],
  ['Share right', 'of the last 100 answers; right means within 0.5 of the truth, −1 or +1'],
  ['Ignored error', 'errors below the dotted line count as none'],
  ['✓ or ✗', 'a test after each puzzle: learning off, no noise, 32 new sequences; passed only if '
    + 'every answer is right'],
]


/** The starting state of a preset: traits drawn with its seed, then its own. */
function settings({ seed, traits }) {
  return { seed, sigma: 0.1, ...draw_traits(seeded(seed)), ...traits }
}


export default function CircuitDashboard() {
  const [phases, setPhases] = useState(PRESETS[0].phases)
  const [params, setParams] = useState(() => settings(PRESETS[0]))
  const [active, setActive] = useState(PRESETS[0].name)
  const [pick, setPick] = useState(null)

  const { run, ms } = useRun(() => {
    const { seed, sigma, ...traits } = params
    return simulate(phases, { traits, seed, sigma })
  }, [phases, params])
  const player = usePlayer(run?.n ?? 0, 1, 50, 20)

  const edit = fn => { fn(); setActive(null) }
  const change = (k, v) => edit(() => setParams(p => ({ ...p,
    [k]: WHOLE.includes(k) ? Math.round(v) : v })))
  const load = preset => {
    setPhases(preset.phases)
    setParams(settings(preset))
    setActive(preset.name)
    setPick(null)
    player.rewind()
  }

  const parameters = <>
    {GROUPS.map(([title, specs]) => (
      <ParamGroup key={title} title={title} specs={specs} values={params} onChange={change} />
    ))}
    <div className="arlu-row">
      <button onClick={() => edit(() => setParams(p => settings({ seed: p.seed + 1 })))}>
        Random circuit</button>
      <button onClick={() => change('seed', params.seed + 1)}>Same traits, new wiring</button>
    </div>
  </>

  return (
    <div className="arlu">
      <style dangerouslySetInnerHTML={{ __html: CSS }} />
      <Phases phases={phases} onChange={p => edit(() => setPhases(p))} />
      {run ? <>
        <PhaseTransport run={run} player={player} speeds={[1, 2000]} ms={ms} />
        <div className="arlu-main">
          <svg viewBox="0 0 400 730" className="arlu-figure" role="img"
            aria-label="The circuit: inputs at the top, its cells and connections, and its answer">
            <Wiring run={run} i={player.i} pick={pick} onPick={setPick}
              puzzle={puzzle_at(run.phases, player.i)} />
            <Answer run={run} player={player} />
          </svg>
          <Tabs tabs={{ State: <State run={run} player={player} pick={pick} />,
            Parameters: parameters }} />
        </div>
      </> : <p className="arlu-note">Simulating…</p>}
      <Cards guide={GUIDE} presets={PRESETS} active={active} onLoad={load} />
    </div>
  )
}


/** The puzzle shown at step i. */
export function puzzle_at(phases, i) {
  let end = 0
  return phases.find(p => (end += p.length) > i).puzzle
}


/** Editor of the puzzles to learn, one after another. */
export function Phases({ phases, onChange }) {
  return <ProtocolEditor title="Puzzles" blocks={phases} onChange={onChange} columns={COLUMNS}
    added={phase('xor', 4000)} max={MOST} unit="steps"
    note="learned in this order, without being told when one ends." />
}


/** The transport bar, with the result of the test after each puzzle. */
export function PhaseTransport({ run, player, speeds, ms }) {
  const bands = run.phases.map(({ puzzle, length }, k) => {
    const { solved, count } = run.tests[k], of = run.M > 1 ? ` (${count} of ${run.M})` : ''
    return { length, label: `${solved ? '✓' : '✗'} ${MENU[puzzle]}${of}` }
  })
  return <Transport player={player} bands={bands} spans={SPANS} speeds={speeds} unit="steps"
    note={`simulated in ${ms.toFixed(0)} ms`} />
}


/** The answer against the truth, and the share of right answers, below the figure's first part. */
export function Answer({ run, player }) {
  const box = { x: 34, w: 332, h: 96 }, plot = { player, unit: 'steps' }
  return <>
    <Readout {...plot} box={{ ...box, y: 462 }} data={run.answer} color="var(--arlu-y)" min={-1.2}
      max={1.2} also={[run.truth, 'var(--arlu-v)']} area={false} label="answer, truth (faint)" />
    <Readout {...plot} box={{ ...box, y: 612 }} data={run.right} color="var(--arlu-R)"
      label="share right, last 100 steps" />
  </>
}


/** Outputs, weights, and errors of member m; traces follow the picked cell, else the output cell. */
export function State({ run, player, pick, m = 0 }) {
  const { M, W, n, stride } = run, { i } = player, circuit = living(run, m, i), wide = W / SIZE
  const j = pick !== null && pick < circuit.T ? pick : 0, name = j ? `cell ${j}` : 'output cell'

  // Series of one member and cell, cut out of those of the whole run
  const series = useMemo(() => {
    const cut = fn => Float32Array.from({ length: n }, (_, t) => fn(t))
    const sizes = Array.from({ length: Math.ceil(n / stride) }, (_, s) => {
      const from = (s * M + m) * W + j * wide
      return run.w.subarray(from, from + wide).reduce((a, v) => a + Math.abs(v), 0) / wide
    })
    return { z: cut(t => run.z[(t * M + m) * SIZE + j]), w: cut(t => sizes[Math.floor(t / stride)]),
      e: cut(t => Math.abs(run.truth[t] - run.z[(t * M + m) * SIZE])),
      score: cut(t => run.score[t * M + m]) }
  }, [run, m, j])

  const at = (i * M + m) * SIZE, row = (Math.floor(i / stride) * M + m) * W + j * wide
  return <>
    <Panel player={player} unit="steps" name="z" title={`output, ${name}`} color="var(--arlu-w)"
      values={run.z.subarray(at, at + circuit.T)} side={4} data={series.z} lo={-1.2} hi={1.2}
      note="map: every cell" />
    <Panel player={player} unit="steps" name="w" title={`weights, ${name}`} color="var(--arlu-w)"
      values={run.w.subarray(row, row + wide)} side={6} data={series.w} lo={0} hi={0.5}
      top={1} note="trace: mean size" />
    <Panel player={player} unit="steps" name="|e|" title="error, ignored below dots"
      color="var(--arlu-d)" data={series.e} lo={0} hi={2} mark={circuit.traits.tol} />
    <Panel player={player} unit="steps" name="s" title="recent squared error" color="var(--arlu-u)"
      data={series.score} />
  </>
}
