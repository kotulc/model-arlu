/**
 * Dashboard of a population of random circuits learning puzzles side by side: who is accurate, who
 * answers, who is dropped or restarted. Any change reruns it from birth.
 */
import { useMemo, useState } from 'react'
import { Answer, PhaseTransport, Phases, State, puzzle_at } from './CircuitDashboard'
import { BOUNDS, SIZE, STRATEGIES, simulate } from './circuit'
import { fmt } from './charts'
import { ParamGroup } from './controls'
import { Cards, Panel, Tabs, usePlayer, useRun } from './player'
import { PRESETS } from './population-presets'
import { CSS } from './style'
import { Wiring, living } from './Wiring'


const INITIAL = { members: 16, strategy: 'all', sigma: 0.1, seed: 0 }
const SPECS = [['members', ['M'], 'circuits', 1, 24], ['sigma', ['σ'], 'input noise', 0, 0.5]]
const TRAITS = { eta: 'learning rate', scale: 'first weights', tol: 'ignored error',
  recall: 'share with memory' }
const COLUMNS = 110  // of the error map
const LOW = 1e-3, TOP = 3  // error range of the traits plot

const GUIDE = [
  ['Rows', 'one per circuit, over the whole run. Stronger pink is more recent error; empty once '
    + 'dropped'],
  ['Blue marks', 'who answers: the circuit with the least recent error'],
  ['Bars between', 'a restart: the worst circuit begins again with new random traits'],
  ['Click a row', 'to look inside that circuit in the Circuit tab; click it again to follow whoever '
    + 'answers'],
  ['All learn', 'every circuit corrects itself at every step, not only the one that answers'],
  ['Who stays', 'is decided every 300 steps. A restarted circuit may answer after 1,500'],
  ['Traits', 'a dot per circuit: what it was born with against its last recent error'],
  ['✓ or ✗', 'whether the population passes a test after each puzzle: learning off, no noise, 32 new '
    + 'sequences, every answer right. In brackets: how many circuits would pass'],
]


export default function PopulationDashboard() {
  const [phases, setPhases] = useState(PRESETS[0].phases)
  const [params, setParams] = useState({ ...INITIAL, ...PRESETS[0].params })
  const [active, setActive] = useState(PRESETS[0].name)
  const [member, setMember] = useState(null)  // the circuit to look into; null for who answers

  const { run, ms } = useRun(() => simulate(phases, params), [phases, params])
  const player = usePlayer(run?.n ?? 0, 1, 200, 200)

  const edit = fn => { fn(); setActive(null) }
  const change = (k, v) => edit(() => setParams(p => ({ ...p, [k]: v })))
  const load = preset => {
    setPhases(preset.phases)
    setParams({ ...INITIAL, ...preset.params })
    setActive(preset.name)
    setMember(null)
    player.rewind()
  }

  const parameters = <>
    <ParamGroup title="Population" specs={SPECS} values={params}
      onChange={(k, v) => change(k, k === 'members' ? Math.round(v) : v)} />
    <fieldset className="arlu-group">
      <legend>Who stays</legend>
      <select value={params.strategy} aria-label="Who stays"
        onChange={e => change('strategy', e.target.value)}>
        {Object.entries(STRATEGIES).map(([k, [label]]) => <option key={k} value={k}>{label}</option>)}
      </select>
    </fieldset>
    <div className="arlu-row">
      <button onClick={() => change('seed', params.seed + 1)}>New random population</button>
    </div>
  </>

  return (
    <div className="arlu">
      <style dangerouslySetInnerHTML={{ __html: CSS }} />
      <Phases phases={phases} onChange={p => edit(() => setPhases(p))} />
      {run ? <>
        <PhaseTransport run={run} player={player} speeds={[1, 4000]} ms={ms} />
        <div className="arlu-main">
          <svg viewBox="0 0 400 730" className="arlu-figure" role="img"
            aria-label="Recent error of every circuit over the run, and the population's answer">
            <Members run={run} player={player} member={member} onPick={setMember} />
            <Answer run={run} player={player} />
          </svg>
          <Tabs tabs={{ State: <Crowd run={run} player={player} />,
            Circuit: <Member run={run} player={player} member={member} />,
            Traits: <Traits run={run} />, Parameters: parameters }} />
        </div>
      </> : <p className="arlu-note">Simulating…</p>}
      <Cards guide={GUIDE} presets={PRESETS} active={active} onLoad={load} />
    </div>
  )
}


/** The recent error of every circuit over the run, or the zoomed interval, and who answers. */
function Members({ run, player, member, onPick }) {
  const { M, n } = run, [a, b] = player.view ?? [0, n], x = 34, y = 30, w = 332
  const row = Math.min(390 / M, 40), col = w / COLUMNS, at = t => x + (t - a) / (b - a) * w

  const rows = useMemo(() => Array.from({ length: M }, (_, m) => {
    const marks = [], top = y + m * row + 1
    for (let c = 0; c < COLUMNS; c++) {
      const t = Math.min(n - 1, Math.floor(a + (c + 0.5) * (b - a) / COLUMNS))
      if (!run.alive[t * M + m]) continue
      marks.push(<rect key={c} x={x + c * col} y={top} width={col} height={row - 2}
        fill="var(--arlu-d)" shapeRendering="crispEdges"
        fillOpacity={0.06 + 0.84 * Math.min(run.score[t * M + m], 1)} />)
      if (run.lead[t] === m) marks.push(<rect key={`lead${c}`} x={x + c * col} width={col + 0.3}
        y={top + row / 2 - 3} height="4" fill="var(--arlu-y)" />)
    }
    for (const { from } of run.lives[m].slice(1)) {
      if (from >= a && from < b) marks.push(<rect key={`from${from}`} x={at(from)} y={top} width="2"
        height={row - 2} fill="var(--site-gray-900)" />)
    }
    return marks
  }), [run, a, b])

  return (
    <g>
      <text x={x - 6} y="16" className="arlu-label">recent error of each circuit · answering:{' '}
        <tspan className="arlu-value">{run.lead[player.i] + 1}</tspan></text>
      {rows.map((marks, m) => (
        <g key={m} className="arlu-member" data-picked={m === member}
          onClick={() => onPick(m === member ? null : m)}>
          <rect x={x} y={y + m * row} width={w} height={row} />
          {marks}
          <text x={x - 6} y={y + (m + 0.5) * row + 4} textAnchor="end" className="arlu-axis">
            {m + 1}</text>
          <title>{`circuit ${m + 1}: error ${fmt(run.score[player.i * M + m])}`}</title>
        </g>
      ))}
      <line x1={at(player.time)} x2={at(player.time)} y1={y} y2={y + M * row}
        className="arlu-playhead" />
    </g>
  )
}


/** The population as a whole: errors, how many are right, how many are left, and changes of who
 * answers. */
function Crowd({ run, player }) {
  const { M, n } = run, at = player.i * M
  const right = (t, m) => Math.abs(run.z[(t * M + m) * SIZE] - run.truth[t]) < 0.5

  // Over the living circuits: mean recent error, and the share right over the last 100 steps
  const { mean, share, changes } = useMemo(() => {
    const mean = new Float32Array(n), now = new Float32Array(n), share = new Float32Array(n)
    const changes = new Float32Array(n)
    for (let t = 0, sum = 0; t < n; t++) {
      for (let m = 0; m < M; m++) {
        if (!run.alive[t * M + m]) continue
        mean[t] += run.score[t * M + m] / run.live[t]
        now[t] += right(t, m) / run.live[t]
      }
      sum += now[t] - (t >= 100 ? now[t - 100] : 0)
      share[t] = sum / Math.min(t + 1, 100)
      changes[t] = t ? changes[t - 1] + (run.lead[t] !== run.lead[t - 1]) : 0
    }
    return { mean, share, changes }
  }, [run])

  const map = fn => Array.from({ length: M }, (_, m) => (run.alive[at + m] ? fn(m) : 0))
  return <>
    <Panel player={player} unit="steps" name="s" title="error of who answers" color="var(--arlu-d)"
      values={map(m => run.score[at + m])} side={5} data={run.best}
      also={[mean, 'var(--arlu-v)', 'mean']} note="squares: circuits" />
    <Panel player={player} unit="steps" name="%" title="share of circuits right" color="var(--arlu-R)"
      values={map(m => +right(player.i, m))} side={5} data={share} note="squares: right now" />
    <Panel player={player} unit="steps" name="n" title="circuits left" color="var(--arlu-u)"
      data={run.live} hi={M} />
    <Panel player={player} unit="steps" name="k" title="times who answers changed"
      color="var(--arlu-y)" data={changes} hi={Math.max(changes[n - 1], 1)} />
  </>
}


/** Inside one circuit: its wiring, traits, and state. Without a member, whoever answers now. */
function Member({ run, player, member }) {
  const { i } = player, [pick, setPick] = useState(null)
  const m = Math.min(member ?? run.lead[i], run.M - 1), { traits } = living(run, m, i)
  const state = !run.alive[i * run.M + m] ? ', dropped' : member === null ? ', answering now' : ''
  return <>
    <p className="arlu-note"><b>Circuit {m + 1}{state}</b>: {Object.entries(TRAITS).map(([k, label]) =>
      `${label} ${fmt(traits[k], 2)}`).join(' · ')}</p>
    <svg viewBox="0 0 400 415" className="arlu-figure">
      <Wiring run={run} m={m} i={i} pick={pick} onPick={setPick}
        puzzle={puzzle_at(run.phases, i)} />
    </svg>
    <State run={run} player={player} pick={pick} m={m} />
  </>
}


/** One dot per circuit ever born: a trait against its last recent error, on a log scale. */
function Traits({ run }) {
  const [name, setName] = useState('eta'), [low, high] = BOUNDS[name], W = 340, H = 230
  const px = v => 44 + (W - 60) * (v - low) / (high - low)
  const py = e => 10 + (H - 50) * Math.log(Math.min(Math.max(e, LOW), TOP) / TOP) / Math.log(LOW / TOP)

  // The last step of each life, whether ended by a restart, a drop, or the run
  const dots = run.lives.flatMap((lives, m) => lives.map(({ from, circuit }, k) => {
    let t = (lives[k + 1]?.from ?? run.n) - 1
    while (t > from && !run.alive[t * run.M + m]) t--
    const kept = t === run.n - 1
    return { m, v: circuit.traits[name], error: run.score[t * run.M + m], kept,
      lead: kept && run.lead[t] === m }
  }))
  return (
    <figure className="arlu-panel">
      <figcaption><b>Last error</b> by
        <select value={name} aria-label="Trait" style={{ width: 'auto' }}
          onChange={e => setName(e.target.value)}>
          {Object.entries(TRAITS).map(([k, label]) => <option key={k} value={k}>{label}</option>)}
        </select></figcaption>
      <svg viewBox={`0 0 ${W} ${H}`}>
        {[1, 0.1, 0.01, 0.001].map(e => <g key={e}>
          <line x1="44" x2={W - 8} y1={py(e)} y2={py(e)} className="arlu-baseline"
            strokeOpacity="0.4" />
          <text x="36" y={py(e) + 4} textAnchor="end" className="arlu-axis">{e}</text>
        </g>)}
        <text x="44" y={H - 14} className="arlu-axis">{low}</text>
        <text x={W - 8} y={H - 14} textAnchor="end" className="arlu-axis">{high}</text>
        {dots.map((d, k) => <circle key={k} cx={px(d.v)} cy={py(d.error)} r={d.lead ? 7 : 5}
          fill={d.lead ? 'var(--arlu-y)' : 'var(--arlu-d)'} fillOpacity={d.kept ? 1 : 0.35}
          className="arlu-ring">
          <title>{`circuit ${d.m + 1}: ${TRAITS[name]} ${fmt(d.v)}, error ${fmt(d.error)}`}</title>
        </circle>)}
      </svg>
      <p>lower is better · blue: who answers at the end · faint: dropped or restarted</p>
    </figure>
  )
}
