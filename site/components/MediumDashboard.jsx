/**
 * Dashboard of the adaptive medium: replays recorded test runs of scripts/medium.py (site/assets/medium).
 * Four maps at the playhead (input, target, estimate, activity), the activity broken out by tag (channels),
 * the slow links of a chosen cell, traces over time, and the recording's scores.
 */
import { useEffect, useMemo, useState } from 'react'
import { Grid, fmt } from './charts'
import { Cards, Panel, Tabs, Transport, usePlayer } from './player'
import { CSS } from './style'


const ROOT = '/assets/medium/'
const ARROWS = ['↖', '↑', '↗', '←', '·', '→', '↙', '↓', '↘']  // tag d and move e, in compass order
const SPANS = [[25, '25 steps'], [50, '50 steps'], [0, 'whole run']]
const MAP = 150, GAP = 34, SMALL = 64

const GUIDE = [
  ['Input', 'the frame: the ball’s pixel is lit; a hatched band is the occluder, where the ball is hidden'],
  ['Target', 'cells the ball will enter within h steps'],
  ['Estimate', 'activity that reaches each cell within h steps of running the medium without frames, scaled to the step’s largest'],
  ['Activity', 'all activity in each cell now, every tag together'],
  ['Channels', 'the same activity sorted by tag: each small map is one tag, placed by the move it names (· is fresh, untagged activity)'],
  ['Links', 'the chosen cell’s weights W[d, e]: row d is the tag activity arrives with, column e the neighbor it is sent to. Click any map to choose a cell'],
  ['Keep going', 'per cell, the share of its link weight that continues in the same direction (diagonal of W)'],
]


/** Recordings are int8 arrays in base64, scaled by 100 (targets by 1). */
function decode(d) {
  const int8 = s => new Int8Array(Uint8Array.from(atob(s), ch => ch.charCodeAt(0)).buffer)
  const float = (s, scale) => Float32Array.from(int8(s), v => v / scale)
  return { ...d, x: float(d.x, d.scale), y: float(d.y, d.scale), t: float(d.t, 1), a: float(d.a, d.scale),
    links: float(d.links, d.scale) }
}


/** Slices per step and the traces drawn beside the maps. */
function series(rec, k) {
  const n = rec.steps, N2 = rec.size * rec.size, H = rec.horizons.length
  const map = (arr, i) => arr.subarray((i * H + k) * N2, (i * H + k + 1) * N2)
  const channel = (i, d) => rec.a.subarray((i * 9 + d) * N2, (i * 9 + d + 1) * N2)
  const total = i => {
    const out = new Float32Array(N2)
    for (let d = 0; d < 9; d++) channel(i, d).forEach((v, j) => { out[j] += v })
    return out
  }
  const out = { activity: new Float32Array(n), on: new Float32Array(n), off: new Float32Array(n) }
  for (let i = 0; i < n; i++) {
    const t = map(rec.t, i), y = map(rec.y, i)
    let on = 0, off = 0, hits = 0
    for (let j = 0; j < N2; j++) {
      if (t[j] > 0) { on += y[j]; hits++ } else off += y[j]
    }
    out.activity[i] = total(i).reduce((a, v) => a + v, 0)
    out.on[i] = hits ? on / hits : 0
    out.off[i] = off / (N2 - hits)
  }
  return { ...out, map, channel, total }
}


/** Per cell, the share of link weight that keeps the direction it arrived with. */
function keepGoing(rec) {
  const N2 = rec.size * rec.size, out = new Float32Array(N2)
  for (let j = 0; j < N2; j++) {
    let diag = 0, all = 0
    for (let d = 0; d < 9; d++) for (let e = 0; e < 9; e++) {
      const w = rec.links[j * 81 + d * 9 + e]
      all += w
      if (d === e && d !== 4) diag += w
    }
    out[j] = all ? diag / all : 0
  }
  return out
}


/** Replay of one recorded test run, with recording and horizon pickers. */
export default function MediumDashboard() {
  const [index, setIndex] = useState(null)
  const [pick, setPick] = useState({ name: null, k: 2 })
  const [rec, setRec] = useState(null)
  const [cell, setCell] = useState(null)

  useEffect(() => {
    fetch(ROOT + 'index.json').then(r => r.json()).then(d => {
      setIndex(d)
      setPick(p => ({ ...p, name: p.name ?? d[0].name }))
    })
  }, [])
  useEffect(() => {
    if (!pick.name) return
    let live = true
    fetch(`${ROOT}${pick.name}.json`).then(r => r.json()).then(d => live && setRec(decode(d)))
    return () => { live = false }
  }, [pick.name])

  const player = usePlayer(rec?.steps ?? 1, 1, 50, 4)
  const run = useMemo(() => rec && series(rec, Math.min(pick.k, rec.horizons.length - 1)), [rec, pick.k])
  const keep = useMemo(() => rec && keepGoing(rec), [rec])
  if (!index || !rec || !run) return <div className="arlu"><p>Loading recordings…</p></div>

  const entry = index.find(o => o.name === pick.name)
  const k = Math.min(pick.k, rec.horizons.length - 1), h = rec.horizons[k]
  const chosen = cell ?? (rec.size * rec.size) / 2 + rec.size / 2
  const set = (key, value) => setPick(p => ({ ...p, [key]: value }))
  const state = <>
    <Panel player={player} name="a" title="all activity in the medium" color="var(--arlu-y)"
      data={run.activity} lo={0} hi={3} unit="steps" />
    <Panel player={player} name="y" title="mean estimate on target cells, on others (faint)"
      color="var(--arlu-R)" data={run.on} also={[run.off, 'var(--arlu-zneg)', 'off']} lo={0} hi={1}
      unit="steps" />
  </>

  return (
    <div className="arlu">
      <style dangerouslySetInnerHTML={{ __html: CSS }} />
      <div className="arlu-row">
        <label>Recording <select value={pick.name} onChange={e => set('name', e.target.value)}>
          {index.map(o => <option key={o.name} value={o.name}>{o.label}</option>)}
        </select></label>
        <label>Horizon <select value={k} onChange={e => set('k', +e.target.value)}>
          {rec.horizons.map((v, i) => <option key={v} value={i}>{v} step{v > 1 ? 's' : ''}</option>)}
        </select></label>
      </div>
      <Transport player={player} bands={[{ length: rec.steps, label: entry?.world ?? '' }]} spans={SPANS}
        speeds={[1, 30]} unit="steps" note={`${rec.size} × ${rec.size} cells`} />
      <div className="arlu-main">
        <Maps rec={rec} run={run} i={player.i} h={h} cell={chosen} onPick={setCell} />
        <Tabs tabs={{
          Channels: <Channels rec={rec} run={run} i={player.i} cell={chosen} onPick={setCell} />,
          Links: <Links rec={rec} keep={keep} cell={chosen} onPick={setCell} />,
          State: state,
          Scores: <Scores scores={entry?.scores} horizons={rec.horizons} />,
        }} />
      </div>
      <Cards guide={GUIDE} presets={[]} />
    </div>
  )
}


/** A map with rings at the ball, the occluder hatched, the chosen cell outlined, and click to choose. */
function Map({ rec, x, label, values, color, max, left, top, size, cell, onPick }) {
  const side = rec.size, step = size / side
  const click = e => {
    const box = e.currentTarget.getBoundingClientRect()
    const c = Math.floor((e.clientX - box.left) / box.width * side)
    const r = Math.floor((e.clientY - box.top) / box.height * side)
    onPick(r * side + c)
  }
  return (
    <g>
      {label && <text x={left} y={top - 8} className="arlu-label">{label}</text>}
      <Grid x={left} y={top} size={size} side={side} values={values} color={color} max={max} gap={1} />
      {rec.hidden && rec.hidden.map((v, j) => v > 0 && (
        <rect key={`h${j}`} x={left + (j % side) * step} y={top + Math.floor(j / side) * step} width={step}
          height={step} fill="var(--arlu-zneg)" fillOpacity="0.12" />))}
      {Array.from(x).map((v, j) => v > 0.5 && (
        <circle key={j} cx={left + (j % side + 0.5) * step} cy={top + (Math.floor(j / side) + 0.5) * step}
          r={step * 0.45} fill="none" stroke="var(--arlu-y)" strokeWidth="1.5" />))}
      <rect x={left + (cell % side) * step} y={top + Math.floor(cell / side) * step} width={step}
        height={step} fill="none" stroke="var(--arlu-v)" strokeWidth="1.5" />
      <rect x={left} y={top} width={size} height={size} fill="transparent" onClick={click}
        style={{ cursor: 'crosshair' }} />
    </g>
  )
}


/** The four maps at the playhead. */
function Maps({ rec, run, i, h, cell, onPick }) {
  const N2 = rec.size * rec.size, x = rec.x.subarray(i * N2, (i + 1) * N2)
  const maps = [
    ['Input', x, 'var(--arlu-y)', 1],
    [`Target, h = ${h}`, run.map(rec.t, i).map(v => (v + 1) / 2), 'var(--arlu-v)', 1],
    ['Estimate', run.map(rec.y, i), 'var(--arlu-R)', 1],
    ['Activity', run.total(i), 'var(--arlu-u)', 1],
  ]
  return (
    <svg viewBox={`0 0 ${2 * MAP + 20} ${2 * (MAP + GAP)}`} className="arlu-figure" role="img"
      aria-label="Input, target, estimate, and activity maps at the playhead">
      {maps.map(([label, values, color, max], m) => (
        <Map key={label} rec={rec} x={x} label={label} values={values} color={color} max={max}
          left={(m % 2) * (MAP + 20)} top={Math.floor(m / 2) * (MAP + GAP) + GAP - 10} size={MAP}
          cell={cell} onPick={onPick} />))}
    </svg>
  )
}


/** The activity sorted by tag: nine small maps in compass order. */
function Channels({ rec, run, i, cell, onPick }) {
  const N2 = rec.size * rec.size, x = rec.x.subarray(i * N2, (i + 1) * N2), pad = 22
  return (
    <div className="arlu-stack">
      <svg viewBox={`0 0 ${3 * (SMALL + pad)} ${3 * (SMALL + pad)}`} className="arlu-figure" role="img"
        aria-label="Activity by tag">
        {ARROWS.map((arrow, d) => (
          <Map key={d} rec={rec} x={x} label={`${arrow} ${d === 4 ? 'fresh' : ''}`} values={run.channel(i, d)}
            color="var(--arlu-u)" max={1} left={(d % 3) * (SMALL + pad)}
            top={Math.floor(d / 3) * (SMALL + pad) + 16} size={SMALL} cell={cell} onPick={onPick} />))}
      </svg>
      <p>Each map is one tag: activity that arrived moving that way. A moving ball keeps its activity in the
        tags of its direction.</p>
    </div>
  )
}


/** A 9 x 9 heat matrix of links, rows: tag in, columns: neighbor sent to. */
function Matrix({ values, left, top, size, label }) {
  const step = size / 9, max = Math.max(...values, 1e-9)
  return (
    <g>
      <text x={left} y={top - 22} className="arlu-label">{label}</text>
      {ARROWS.map((a, e) => <text key={`c${e}`} x={left + (e + 0.5) * step} y={top - 4} fontSize="9"
        textAnchor="middle" fill="currentColor">{a}</text>)}
      {ARROWS.map((a, d) => <text key={`r${d}`} x={left - 4} y={top + (d + 0.7) * step} fontSize="9"
        textAnchor="end" fill="currentColor">{a}</text>)}
      {Array.from(values).map((v, j) => (
        <rect key={j} x={left + (j % 9) * step + 0.5} y={top + Math.floor(j / 9) * step + 0.5}
          width={step - 1} height={step - 1} fill="var(--arlu-R)" fillOpacity={0.08 + 0.92 * v / max} />))}
    </g>
  )
}


/** The chosen cell's links, the mean over cells, and the keep-going map. */
function Links({ rec, keep, cell, onPick }) {
  const N2 = rec.size * rec.size, own = rec.links.subarray(cell * 81, cell * 81 + 81)
  const mean = new Float32Array(81)
  for (let j = 0; j < N2; j++) for (let m = 0; m < 81; m++) mean[m] += rec.links[j * 81 + m] / N2
  const row = Math.floor(cell / rec.size), col = cell % rec.size, size = 130
  return (
    <div className="arlu-stack">
      <svg viewBox={`0 0 ${3 * size + 80} ${size + 40}`} className="arlu-figure" role="img"
        aria-label="Links of the chosen cell">
        <Matrix values={own} left={20} top={32} size={size} label={`Cell (${row}, ${col})`} />
        <Matrix values={mean} left={size + 50} top={32} size={size} label="Mean over cells" />
        <Map rec={rec} x={new Float32Array(N2)} label="Keep going" values={keep} color="var(--arlu-v)"
          max={Math.max(...keep, 1e-9)} left={2 * size + 80} top={10} size={size} cell={cell}
          onPick={onPick} />
      </svg>
      <p>Rows: the tag activity arrives with. Columns: the neighbor it is sent to. A bright diagonal means
        "keep going the way you came". Links are the slow weights, frozen during the test.</p>
    </div>
  )
}


/** The recording's test scores, mean over seeds. */
function Scores({ scores, horizons }) {
  if (!scores) return <p>No scores recorded.</p>
  const hidden = horizons.some(h => scores[h]?.hidden_auc !== undefined)
  return (
    <div className="arlu-stack">
      <table>
        <thead><tr><th>Horizon</th><th>Near AUC</th><th>Lean</th>{hidden && <th>Hidden AUC</th>}</tr></thead>
        <tbody>{horizons.map(h => (
          <tr key={h}><td>{h}</td><td>{fmt(scores[h].near_auc, 2)}</td><td>{fmt(scores[h].contrast, 2)}</td>
            {hidden && <td>{fmt(scores[h].hidden_auc, 2)}</td>}</tr>
        ))}</tbody>
      </table>
      <p>Near AUC: cells within 3 px of the ball. Lean: activity 2–3 px ahead minus behind, over their sum.
        Hidden AUC: the occluder’s cells. Chance is 0.50 for AUC.</p>
    </div>
  )
}
