/**
 * Dashboard of the space-time medium: a protocol of seeing and running blind on one scene, rerun whole on
 * any change with weights trained in Python, and played back on the medium with the chosen cell's
 * decision broken out: what it sees, its shares round by round, what it turns into, and its lesson.
 */
import { useEffect, useState } from 'react'
import { Grid } from './charts'
import { ParamGroup, ProtocolEditor } from './controls'
import { Cards, Panel, Readout, Tabs, Transport, useRun, usePlayer } from './player'
import { MODELS, PRESETS, WORLD } from './spacetime-presets'
import { MOVES, simulate } from './spacetime'
import { CSS } from './style'


const ROOT = '/assets/spacetime/'
const SPANS = [[30, '30 steps'], [100, '100 steps'], [0, 'whole run']]
const COLORS = ['var(--arlu-y)', 'var(--arlu-u)']
const MODES = { see: 'Sees the frames', blind: 'Runs blind' }
const COLUMNS = [['mode', 'Mode', { options: MODES }], ['length', 'Length (steps)', { min: 1, max: 400, step: 10 }]]
const W = 400, H = 792, MAP = { x: 50, y: 44, size: 300 }, BOX = 66

// Slider specs: [key, [symbol, subscript], description, min, max, scale]
const GROUPS = [
  ['Model', [['rounds', ['r'], 'listening rounds before moving (trained with 2)', 0, 8]]],
  ['Scene', [
    ['objects', ['m'], 'objects', 1, 6],
    ['slow', ['v', 'min'], 'slowest speed, pixels a step (fastest is 1)', 0.25, 1],
    ['texture', ['b'], 'background pattern strength', 0, 0.8],
    ['blocks', ['k'], 'fixed obstacles', 0, 5],
    ['size', ['n'], 'grid side', 10, 40]]],
]
const WHOLE = ['rounds', 'objects', 'blocks', 'size']

const GUIDE = [
  ['Medium', 'what every cell holds at the playhead: the frame while it sees, its own forecast while blind. '
    + 'Two colors show as blue and amber. Lines point where each cell sends its value; longer is surer'],
  ['Cell', 'the chosen cell, outlined: click the medium to choose one; until then the figure follows the '
    + 'busiest cell'],
  ['Sees', 'the change around the cell in the last step: lit up (green) or went dark (orange). Change, not '
    + 'brightness, is what the cell reads, with 3 more steps of it and the shares that brought its value'],
  ['Rounds', 'the cell’s shares over its 9 moves: alone first, then after hearing its neighbors’ shares. '
    + 'The same weights decide every round: this is the model’s depth'],
  ['Turns into', 'with two colors, the share of each color that stays or turns into the other'],
  ['Memory', 'with memory, what the cell saw around it when it was last quiet'],
  ['Lesson', 'what the next frame teaches the cell: more (green) or less (orange) along each move. Every '
    + 'round learns this from the same frame, in Python; here the weights are fixed'],
  ['Overlap', 'of the value that arrives somewhere new, the share that lands where the next frame has it. '
    + 'Blind, it counts from the last frame seen'],
  ['Sure', 'mean top share of the cells that see change: alone (faint) and after listening'],
]


export default function SpacetimeDashboard() {
  const [preset, setPreset] = useState(PRESETS[0])
  const [params, setParams] = useState(settings(PRESETS[0]))
  const [blocks, setBlocks] = useState(PRESETS[0].blocks)
  const [active, setActive] = useState(PRESETS[0].name)
  const [specs, setSpecs] = useState({})
  const [cell, setCell] = useState(null)

  const spec = specs[params.model]
  useEffect(() => {
    if (spec) return
    fetch(`${ROOT}${params.model}.json`).then(r => r.json())
      .then(d => setSpecs(s => ({ ...s, [params.model]: d })))
  }, [params.model])

  // Rerun the whole protocol whenever the model, scene, or blocks change
  const { run, ms } = useRun(() => spec && simulate(spec, world(params, spec), blocks,
    { rounds: params.rounds, seed: params.seed }), [spec, params, blocks])
  const player = usePlayer(run?.n ?? 1, 1, 100, 8)
  if (!run) return <div className="arlu"><p>Loading the model…</p></div>

  const edit = fn => { fn(); setActive(null) }
  const load = p => {
    setPreset(p)
    setParams(settings(p))
    setBlocks(p.blocks)
    setActive(p.name)
    setCell(null)
    player.rewind()
  }
  const set = (k, v) => edit(() => setParams(p => ({ ...p, [k]: WHOLE.includes(k) ? Math.round(v) : v })))
  const i = Math.min(player.i, run.n - 1), chosen = cell ?? busiest(run, i)

  return (
    <div className="arlu">
      <style dangerouslySetInnerHTML={{ __html: CSS }} />
      <ProtocolEditor title="Protocol" blocks={blocks} onChange={b => edit(() => setBlocks(b))}
        columns={COLUMNS} added={{ mode: 'see', length: 20 }} max={400} unit="steps"
        note="blind, the model takes in its own forecast instead of the frame." />
      <Transport player={player} bands={bands(blocks)} spans={SPANS} speeds={[1, 30]} unit="steps"
        note={`${run.m.n} × ${run.m.n} cells · simulated in ${ms.toFixed(0)} ms`} />
      <div className="arlu-main">
        <Figure run={run} player={player} i={i} cell={chosen}
          onPick={j => setCell(j === cell ? null : j)} />
        <Tabs tabs={{
          State: <State run={run} player={player} i={i} />,
          Parameters: <Parameters params={params} spec={spec} set={set}
            reset={() => edit(() => setParams(settings(preset)))} />,
        }} />
      </div>
      <Cards guide={GUIDE} presets={PRESETS} active={active} onLoad={load} />
    </div>
  )
}


/** Flat settings of a preset: model, rounds, seed, and the scene. */
function settings(p) {
  const w = { ...WORLD, ...p.world }
  return { model: p.model, rounds: p.rounds ?? 2, seed: p.seed ?? 1, ...w, slow: w.speed[0] }
}


/** The scene options for simulate. */
function world(p, spec) {
  return { ...WORLD, ...p, speed: [p.slow, 1], colors: spec.colors, swap: spec.colors > 1 ? p.swap : 'none' }
}


/** Timeline bands, one per block; blind blocks are shaded. */
function bands(blocks) {
  return blocks.map(b => ({ label: b.mode === 'see' ? 'sees' : 'runs blind', length: b.length,
    off: b.mode === 'blind', marks: [] }))
}


/** The cell with the most change at step i (the middle if none). */
function busiest(run, i) {
  const N = run.m.N, c = run.changed.subarray(i * N, (i + 1) * N)
  let best = Math.floor(N / 2) + Math.floor(run.m.n / 2), top = 0.1
  c.forEach((v, j) => { if (v > top) { top = v; best = j } })
  return best
}


/** A plane (or two colors) of N values at step i. */
function plane(run, key, i, z = null) {
  const { N, Z } = run.m, at = run[key].subarray(i * Z * N, (i + 1) * Z * N)
  if (z !== null) return at.subarray(z * N, (z + 1) * N)
  const out = new Float32Array(N)
  for (let k = 0; k < Z; k++) for (let j = 0; j < N; j++) out[j] += at[k * N + j]
  return out
}


/** The 3x3 values of a plane around cell j, zero off the grid. */
function around(m, values, j) {
  return MOVES.map(([dy, dx]) => {
    const r = Math.floor(j / m.n) + dy, c = j % m.n + dx
    return r < 0 || r >= m.n || c < 0 || c >= m.n ? 0 : values[r * m.n + c]
  })
}


/** The medium, the chosen cell's decision, and two traces. */
function Figure({ run, player, i, cell, onPick }) {
  const { m } = run, { N, n, Z } = m, R = run.shares.length / (run.n * 9 * N)
  const share = (k, j, e) => run.shares[((i * R + k) * 9 + e) * N + j]
  const pick = [...new Set([0, Math.min(1, R - 1), R - 1])]
  const row = Math.floor(cell / n), col = cell % n
  const lesson = MOVES.map((_, e) => run.lessons[(i * 9 + e) * N + cell])
  const top = Math.max(...lesson.map(Math.abs), 1e-3)
  const now = plane(run, 'view', i), before = i ? plane(run, 'view', i - 1) : now
  const sees = around(m, now.map((v, j) => v - before[j]), cell)
  const turn = Z > 1 ? Array.from({ length: Z * Z }, (_, k) =>
    run.turn[(i * m.K * m.K + Math.floor(k / Z) * m.K + k % Z) * N + cell]) : null
  const memo = m.hidden ? around(m, plane(run, 'memo', i), cell) : null
  const boxes = [['sees', 34, 'Sees: change', sees, 'var(--arlu-c)', 1],
    ...pick.map((k, a) => [`r${k}`, 134 + 80 * a, k ? `Round ${k}` : 'Alone',
      MOVES.map((_, e) => share(k, cell, e)), 'var(--arlu-R)', 1])]
  const lower = [['lesson', 34, 'Lesson', lesson, 'var(--arlu-c)', top],
    ...(turn ? [['turn', 134, 'Turns into', turn, 'var(--arlu-w)', 1]] : []),
    ...(memo ? [['memo', turn ? 214 : 134, 'Memory', memo, 'var(--arlu-v)', 1]] : [])]

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="arlu-figure" role="img"
      aria-label="The medium, the chosen cell's decision, overlap and sureness traces">
      <text x={MAP.x} y={MAP.y - 12} className="arlu-label">
        x · {run.blind[i] ? 'runs blind on its own forecast' : 'sees the frame'}</text>
      <Medium run={run} i={i} cell={cell} onPick={onPick} share={(j, e) => share(R - 1, j, e)} />
      <text x={34} y={392} className="arlu-label">
        Cell ({row}, {col}) · decides where its value goes</text>
      {[...boxes, ...lower].map(([key, x, label, values, color, max], a) => (
        <g key={key}>
          <text x={x} y={(a < boxes.length ? 420 : 524) - 6} className="arlu-label">{label}</text>
          <Grid x={x} y={a < boxes.length ? 420 : 524} size={BOX} side={key === 'turn' ? Z : 3}
            values={values} color={color} neg="var(--arlu-zneg)" max={max} gap={2} />
        </g>
      ))}
      {pick.slice(1).map((k, a) => <text key={k} x={134 + 80 * a + BOX + 7} y={457} fontSize="12"
        className="arlu-label">→</text>)}
      <Readout box={{ x: 34, y: 628, w: 332, h: 50 }} data={run.overlap} color="var(--arlu-R)"
        player={player} label="overlap · lands where it should" />
      <Readout box={{ x: 34, y: 722, w: 332, h: 50 }} data={run.sure} color="var(--arlu-y)"
        player={player} also={[run.alone, 'var(--arlu-y)']} label="sure · after listening, alone (faint)" />
    </svg>
  )
}


/** The medium at step i: what each cell holds, where it sends it, the chosen cell; click to choose. */
function Medium({ run, i, cell, onPick, share }) {
  const { m } = run, { n, N, Z } = m, step = MAP.size / n, held = plane(run, 'view', i)
  const click = e => {
    const box = e.currentTarget.getBoundingClientRect()
    const c = Math.floor((e.clientX - box.left) / box.width * n), r = Math.floor((e.clientY - box.top) / box.height * n)
    onPick(r * n + c)
  }
  const lines = []
  for (let j = 0; j < N; j++) {
    if (held[j] < 0.05) continue
    let dx = 0, dy = 0
    MOVES.forEach(([my, mx], e) => { dx += share(j, e) * mx; dy += share(j, e) * my })
    if (Math.hypot(dx, dy) < 0.2) continue
    const cx = MAP.x + (j % n + 0.5) * step, cy = MAP.y + (Math.floor(j / n) + 0.5) * step
    lines.push(<line key={j} x1={cx} y1={cy} x2={cx + dx * step * 0.9} y2={cy + dy * step * 0.9}
      stroke="var(--arlu-v)" strokeWidth="1.4" strokeLinecap="round" />)
  }
  return (
    <g>
      <rect x={MAP.x - 4} y={MAP.y - 4} width={MAP.size + 8} height={MAP.size + 8} rx="6" className="arlu-frame" />
      <Grid x={MAP.x} y={MAP.y} size={MAP.size} side={n} values={new Float32Array(N)} color={COLORS[0]}
        gap={n > 24 ? 0.5 : 1} />
      {Array.from({ length: Z }, (_, z) => <Paint key={z} n={n} values={plane(run, 'view', i, z)}
        color={COLORS[z]} />)}
      {lines}
      <rect x={MAP.x + (cell % n) * step} y={MAP.y + Math.floor(cell / n) * step} width={step} height={step}
        fill="none" stroke="var(--arlu-d)" strokeWidth="2" />
      <rect x={MAP.x} y={MAP.y} width={MAP.size} height={MAP.size} fill="transparent" onClick={click}
        style={{ cursor: 'crosshair' }} />
    </g>
  )
}


/** One color's values over the medium, as tiles whose opacity is the value. */
function Paint({ n, values, color }) {
  const step = MAP.size / n, gap = n > 24 ? 0.5 : 1
  return <g fill={color}>{Array.from(values).map((v, j) => v > 0.02 && (
    <rect key={j} x={MAP.x + (j % n) * step + gap / 2} y={MAP.y + Math.floor(j / n) * step + gap / 2}
      width={step - gap} height={step - gap} rx={Math.min(2, step / 6)} fillOpacity={Math.min(v, 1)} />))}</g>
}


/** State readouts: maps at the playhead beside traces over the run. */
function State({ run, player, i }) {
  const { N, n } = run.m, next = plane(run, 'frame', Math.min(i + 1, run.n - 1)), hat = plane(run, 'forecast', i)
  const error = next.map((v, j) => v - Math.min(hat[j], 1))
  const changed = run.changed.subarray(i * N, (i + 1) * N)
  return <>
    <Panel player={player} side={n} name="ŷ" title="forecast of the next frame, overlap"
      color="var(--arlu-R)" values={hat} data={run.overlap} lo={0} hi={1} />
    <Panel player={player} side={n} name="e" title="next frame − forecast, mean miss per cell"
      color="var(--arlu-c)" values={error} data={run.miss} lo={0} hi={0.1} top={0.5} />
    <Panel player={player} side={n} name="Δ" title="change seen, cells that see change"
      color="var(--arlu-u)" values={changed} data={run.moving} lo={0} hi={Math.max(...run.moving, 1)} top={1} />
    <Panel player={player} name="s" title="sure after listening, alone" color="var(--arlu-y)"
      data={run.sure} also={[run.alone, 'var(--arlu-y)', 'alone']} lo={0} hi={1} />
    {run.m.hidden ? <Panel player={player} side={n} name="h" title="memory: what was here when quiet"
      color="var(--arlu-v)" values={plane(run, 'memo', i)} data={run.overlap} lo={0} hi={1}
      note="trace: overlap" /> : null}
  </>
}


/** Model and scene controls. */
function Parameters({ params, spec, set, reset }) {
  return <>
    <fieldset className="arlu-group">
      <legend>Weights</legend>
      <label>Trained on <select value={params.model} onChange={e => set('model', e.target.value)}>
        {Object.entries(MODELS).map(([k, label]) => <option key={k} value={k}>{label}</option>)}
      </select></label>
      <p>{spec.C} state numbers, {spec.mix} features, {spec.out} scores per cell:
        {' '}{(spec.C * spec.mix + (spec.C + spec.mix) * spec.out).toLocaleString()} weights shared by all cells, trained for {spec.steps} steps.</p>
    </fieldset>
    {GROUPS.map(([title, specs]) => (
      <ParamGroup key={title} title={title} specs={specs} values={params} onChange={set} />))}
    <div className="arlu-row">
      <label><input type="checkbox" checked={!!params.scroll}
        onChange={e => set('scroll', +e.target.checked)} /> background moves</label>
      {spec.colors > 1 && <label>Color changes <select value={params.swap}
        onChange={e => set('swap', e.target.value)}>
        <option value="none">never</option><option value="hit">on a hit</option>
        <option value="always">every step</option></select></label>}
    </div>
    <div className="arlu-row">
      <button onClick={reset}>Reset to the experiment</button>
      <button onClick={() => set('seed', params.seed + 1)}>New scene</button>
    </div>
  </>
}
