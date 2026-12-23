/**
 * Dashboard of the flow medium: a protocol of seeing and running blind on one scene, rerun whole on any
 * change with weights trained in Python, and played back on the medium with its clusters, its codes, and the
 * chosen cell's decision: what it sees, its shares round by round, its cluster's, and its lesson.
 */
import { useEffect, useState } from 'react'
import { Grid } from './charts'
import { ParamGroup, ProtocolEditor } from './controls'
import { MODELS, PRESETS, WORLD } from './flow-presets'
import { simulate } from './flow'
import { Cards, Panel, Readout, Tabs, Transport, useRun, usePlayer } from './player'
import { CSS } from './style'


const ROOT = '/assets/flow/'
const SPANS = [[30, '30 steps'], [100, '100 steps'], [0, 'whole run']]
const COLORS = ['var(--arlu-y)', 'var(--arlu-u)']
const MODES = { see: 'Sees the frames', blind: 'Runs blind' }
const COLUMNS = [['mode', 'Mode', { options: MODES }], ['length', 'Length (steps)', { min: 1, max: 400, step: 10 }]]
const MOVES = [-1, 0, 1].flatMap(dy => [-1, 0, 1].map(dx => [dy, dx]))
const W = 400, H = 792, MAP = { x: 75, y: 36, size: 250 }, SMALL = 74, BOX = 62

// Slider specs: [key, [symbol, subscript], description, min, max, scale]
const GROUPS = [
  ['Model', [['rounds', ['r'], 'listening rounds before moving (trained with 2)', 0, 8]]],
  ['Scene', [
    ['objects', ['m'], 'objects', 1, 6],
    ['slow', ['v', 'min'], 'slowest speed, pixels a step', 0.25, 2],
    ['fast', ['v', 'max'], 'fastest speed, pixels a step', 0.25, 2],
    ['texture', ['b'], 'background pattern strength', 0, 0.8],
    ['blocks', ['k'], 'fixed obstacles', 0, 5],
    ['size', ['n'], 'grid side (even)', 10, 32]]],
]
const WHOLE = { rounds: 1, objects: 1, blocks: 1, size: 2 }  // sliders in whole steps

const GUIDE = [
  ['Medium', 'what every cell holds at the playhead: the frame while it sees, its own forecast while blind. '
    + 'Two colors show as blue and amber. Lines point where each cell sends its value; longer is farther'],
  ['Clusters', 'the coarser level: every 2 × 2 cells form one cluster, which runs the same model on their mean. '
    + 'Lines point where it sends its value'],
  ['Codes', 'three layers of learned patterns. Green cells have the same code as the chosen cell: they see the '
    + 'same pattern. Gray cells have another; empty ones see no change and have none'],
  ['Cell', 'the chosen cell, outlined: click the medium to choose one; until then the figure follows the '
    + 'busiest cell'],
  ['Sees', 'the change around the cell in the last step: lit up (green) or went dark (orange). Change, not '
    + 'brightness, is what the cell reads, with 3 more steps of it'],
  ['Rounds', 'the cell’s shares over its 9 moves: alone first, then after hearing where its neighbors and its '
    + 'cluster want to go'],
  ['Cluster', 'the number is the share of its value the cell hands to its cluster; the square shows where the '
    + 'cluster sends it, 2 cells per move'],
  ['Turns into', 'with two colors, the share of each color that stays or turns into the other'],
  ['Lesson', 'what the next frame teaches the cell: more (green) or less (orange) along each move. Learning '
    + 'happens in Python; here the weights are fixed'],
  ['Overlap', 'of the value that arrives somewhere new, the share that lands where the next frame has it. '
    + 'Blind, it counts from the last frame seen'],
  ['Sure', 'mean top share of the cells that see change: alone (faint) and after listening'],
]


export default function FlowDashboard() {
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
  const set = (k, v) => edit(() => {
    setParams(p => ({ ...p, [k]: WHOLE[k] ? WHOLE[k] * Math.round(v / WHOLE[k]) : v }))
    if (k === 'size') setCell(null)
  })
  const i = Math.min(player.i, run.n - 1), chosen = cell !== null && cell < run.m.N ? cell : busiest(run, i)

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
  return { model: p.model, rounds: p.rounds ?? 2, seed: p.seed ?? 1, ...w, slow: w.speed[0], fast: w.speed[1] }
}


/** The scene options for simulate. */
function world(p, spec) {
  return { ...WORLD, ...p, speed: [Math.min(p.slow, p.fast), p.fast], colors: spec.colors,
    swap: spec.colors > 1 ? p.swap : 'none' }
}


/** Timeline bands, one per block; blind blocks are shaded. */
function bands(blocks) {
  return blocks.map(b => ({ label: b.mode === 'see' ? 'sees' : 'runs blind', length: b.length,
    off: b.mode === 'blind', marks: [] }))
}


/** The cell with the most change at step i (the middle if none). */
function busiest(run, i) {
  const c = at(run, 'changed', i)
  let best = Math.floor(run.m.N / 2) + Math.floor(run.m.n / 2), top = 0.1
  c.forEach((v, j) => { if (v > top) { top = v; best = j } })
  return best
}


/** What the run logged under `key` at step i. */
function at(run, key, i) {
  const size = run[key].length / run.n
  return run[key].subarray(i * size, (i + 1) * size)
}


/** Values per cell at step i: one color z, or all colors summed. */
function plane(run, key, i, z = null) {
  const { N, Z } = run.m, all = at(run, key, i)
  if (z !== null) return all.subarray(z * N, (z + 1) * N)
  const out = new Float32Array(N)
  for (let k = 0; k < Z; k++) for (let j = 0; j < N; j++) out[j] += all[k * N + j]
  return out
}


/** The 3x3 values of a plane around cell j, zero off the grid. */
function around(m, values, j) {
  return MOVES.map(([dy, dx]) => {
    const r = Math.floor(j / m.n) + dy, c = j % m.n + dx
    return r < 0 || r >= m.n || c < 0 || c >= m.n ? 0 : values[r * m.n + c]
  })
}


/** Mean displacement of the shares of node j among N, in steps of its own grid: [dy, dx]. */
function aim(shares, j, N) {
  return MOVES.reduce(([y, x], [dy, dx], e) => [y + shares[e * N + j] * dy, x + shares[e * N + j] * dx], [0, 0])
}


/** The medium, clusters and codes, the chosen cell's decision, and two traces. */
function Figure({ run, player, i, cell, onPick }) {
  const { m } = run, { N, n, Z } = m, half = n / 2, M = half * half, R = run.shares.length / (run.n * 9 * N)
  const shares = at(run, 'shares', i), above = at(run, 'above', i), codes = at(run, 'codes', i)
  const parent = m.fine.parent[cell], group = at(run, 'group', i)
  const pick = [...new Set([0, Math.min(1, R - 1), R - 1])]
  const lesson = MOVES.map((_, e) => at(run, 'lessons', i)[e * N + cell])
  const now = plane(run, 'view', i), before = i ? plane(run, 'view', i - 1) : now
  const sees = around(m, now.map((v, j) => v - before[j]), cell)

  // Codes: 1 where a cell shares the chosen cell's code, faintly negative where it has another
  const same = k => Array.from(codes.subarray(k * N, (k + 1) * N), (c, _, all) =>
    (c < 0 ? 0 : c === codes[k * N + cell] ? 1 : -0.4))
  const upper = [['sees', 34, 'Sees: change', sees, 'var(--arlu-c)', 1],
    ...pick.map((k, a) => [`r${k}`, 134 + 80 * a, k ? `Round ${k}` : 'Alone',
      MOVES.map((_, e) => shares[(k * 9 + e) * N + cell]), 'var(--arlu-R)', 1])]
  const lower = [['lesson', 34, 'Lesson', lesson, 'var(--arlu-c)', Math.max(...lesson.map(Math.abs), 1e-3)],
    ['cluster', 134, `Cluster ${group[cell].toFixed(2)}`, MOVES.map((_, e) => above[e * M + parent]), 'var(--arlu-w)', 1],
    ...(Z > 1 ? [['turn', 214, 'Turns into', Array.from({ length: Z * Z }, (_, k) => at(run, 'turn', i)[k * N + cell]),
      'var(--arlu-u)', 1]] : [])]
  const row = 344, place = k => 34 + k * 86

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="arlu-figure" role="img"
      aria-label="The medium, its clusters and codes, the chosen cell's decision, overlap and sureness traces">
      <text x={MAP.x} y={MAP.y - 12} className="arlu-label">
        x · {run.blind[i] ? 'runs blind on its own forecast' : 'sees the frame'}</text>
      <Medium run={run} i={i} cell={cell} onPick={onPick} />

      <text x={place(0)} y={row - 14} className="arlu-label">Clusters</text>
      <Grid x={place(0)} y={row - 8} size={SMALL} side={half} values={at(run, 'held', i)} color={COLORS[0]} gap={1} />
      <Lines box={{ x: place(0), y: row - 8, size: SMALL }} side={half} held={at(run, 'held', i)}
        to={j => aim(above, j, M)} width={1} />
      <rect x={place(0) + (parent % half) * SMALL / half} y={row - 8 + Math.floor(parent / half) * SMALL / half}
        width={SMALL / half} height={SMALL / half} fill="none" stroke="var(--arlu-d)" strokeWidth="1.5" />
      {Array.from({ length: m.depth }, (_, k) => (
        <g key={k}>
          <text x={place(k + 1)} y={row - 14} className="arlu-label">Codes {k + 1}</text>
          <Grid x={place(k + 1)} y={row - 8} size={SMALL} side={n} values={same(k)} color="var(--arlu-R)"
            neg="var(--arlu-ink)" gap={0.4} />
        </g>
      ))}

      <text x={34} y={436} className="arlu-label">
        Cell ({Math.floor(cell / n)}, {cell % n}) · decides where its value goes</text>
      {[...upper, ...lower].map(([key, x, label, values, color, max], a) => (
        <g key={key}>
          <text x={x} y={(a < upper.length ? 462 : 550) - 6} className="arlu-label">{label}</text>
          <Grid x={x} y={a < upper.length ? 462 : 550} size={BOX} side={key === 'turn' ? Z : 3}
            values={values} color={color} neg="var(--arlu-zneg)" max={max} gap={2} />
        </g>
      ))}
      {pick.slice(1).map((k, a) => <text key={k} x={134 + 80 * a + BOX + 4} y={497} fontSize="12"
        className="arlu-label">→</text>)}
      <Readout box={{ x: 34, y: 650, w: 332, h: 38 }} data={run.overlap} color="var(--arlu-R)"
        player={player} label="overlap · lands where it should" />
      <Readout box={{ x: 34, y: 734, w: 332, h: 38 }} data={run.sure} color="var(--arlu-y)"
        player={player} also={[run.alone, 'var(--arlu-y)']} label="sure · after listening, alone (faint)" />
    </svg>
  )
}


/** The medium at step i: what each cell holds, where it sends it, the chosen cell; click to choose. */
function Medium({ run, i, cell, onPick }) {
  const { m } = run, { n, N, Z } = m, step = MAP.size / n, M = N / 4
  const last = at(run, 'shares', i).subarray(-9 * N), above = at(run, 'above', i), group = at(run, 'group', i)
  const click = e => {
    const box = e.currentTarget.getBoundingClientRect()
    const c = Math.floor((e.clientX - box.left) / box.width * n), r = Math.floor((e.clientY - box.top) / box.height * n)
    onPick(Math.min(r, n - 1) * n + Math.min(c, n - 1))
  }

  // A cell's own moves, plus the share that goes along with its cluster, 2 cells per move
  const to = j => {
    const own = aim(last, j, N), joint = aim(above, m.fine.parent[j], M)
    return [0, 1].map(a => own[a] + 2 * group[j] * joint[a])
  }
  return (
    <g>
      <rect x={MAP.x - 4} y={MAP.y - 4} width={MAP.size + 8} height={MAP.size + 8} rx="6" className="arlu-frame" />
      <Grid x={MAP.x} y={MAP.y} size={MAP.size} side={n} values={new Float32Array(N)} color={COLORS[0]}
        gap={n > 24 ? 0.5 : 1} />
      {Array.from({ length: Z }, (_, z) => <Paint key={z} n={n} values={plane(run, 'view', i, z)}
        color={COLORS[z]} />)}
      <Lines box={MAP} side={n} held={plane(run, 'view', i)} to={to} width={1.4} />
      <rect x={MAP.x + (cell % n) * step} y={MAP.y + Math.floor(cell / n) * step} width={step} height={step}
        fill="none" stroke="var(--arlu-d)" strokeWidth="2" />
      <rect x={MAP.x} y={MAP.y} width={MAP.size} height={MAP.size} fill="transparent" onClick={click}
        style={{ cursor: 'crosshair' }} />
    </g>
  )
}


/** A line per node that holds something and sends it elsewhere, along its mean move. */
function Lines({ box, side, held, to, width }) {
  const step = box.size / side
  return <g stroke="var(--arlu-v)" strokeWidth={width} strokeLinecap="round">{Array.from(held, (v, j) => {
    if (v < 0.05) return null
    const [dy, dx] = to(j)
    if (Math.hypot(dx, dy) < 0.2) return null
    const x = box.x + (j % side + 0.5) * step, y = box.y + (Math.floor(j / side) + 0.5) * step
    return <line key={j} x1={x} y1={y} x2={x + dx * step * 0.9} y2={y + dy * step * 0.9} />
  })}</g>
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
  const { n } = run.m, next = plane(run, 'frame', Math.min(i + 1, run.n - 1)), hat = plane(run, 'forecast', i)
  const error = next.map((v, j) => v - Math.min(hat[j], 1)), top = Math.max(...run.kinds, 1)
  return <>
    <Panel player={player} side={n} name="ŷ" title="forecast of the next frame, overlap"
      color="var(--arlu-R)" values={hat} data={run.overlap} lo={0} hi={1} />
    <Panel player={player} side={n} name="e" title="next frame − forecast, mean miss per cell"
      color="var(--arlu-c)" values={error} data={run.miss} lo={0} hi={0.1} top={0.5} />
    <Panel player={player} side={n} name="Δ" title="change seen, cells that see change"
      color="var(--arlu-u)" values={at(run, 'changed', i)} data={run.moving} lo={0} hi={Math.max(...run.moving, 1)} top={1} />
    <Panel player={player} side={n} name="u" title="share handed to the cluster" color="var(--arlu-w)"
      values={at(run, 'group', i)} data={run.joined} lo={0} hi={1} note="trace: mean where change is seen" />
    <Panel player={player} name="k" title={`different codes in use, layer ${run.m.depth}`} color="var(--arlu-y)"
      data={run.kinds} lo={0} hi={top} />
  </>
}


/** Model and scene controls. */
function Parameters({ params, spec, set, reset }) {
  const sum = f => spec.levels.reduce((s, v) => s + f(v), 0)
  const weights = sum(v => v.C * spec.mix + (v.C + spec.mix + spec.depth * spec.protos) * v.out)
  const numbers = sum(v => v.codes.reduce((s, c) => s + Math.floor(c.unit.length * 3 / 8), 0))  // base64 of halves
  return <>
    <fieldset className="arlu-group">
      <legend>Weights</legend>
      <label>Trained on <select value={params.model} onChange={e => set('model', e.target.value)}>
        {Object.entries(MODELS).map(([k, label]) => <option key={k} value={k}>{label}</option>)}
      </select></label>
      <p>Two levels, {spec.depth} code layers each: {weights.toLocaleString()} weights and {numbers.toLocaleString()}
        {' '}prototype numbers shared by all cells, trained for {spec.steps} steps.</p>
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
