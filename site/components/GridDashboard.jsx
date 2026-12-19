/**
 * Dashboard of the grid study: replays recorded test runs of scripts/grid.py (site/assets/grid).
 * Four maps at the playhead (input, target, estimate, surprise) for one horizon, their traces over
 * time beside them, and the variant's scores.
 */
import { useEffect, useMemo, useState } from 'react'
import { Grid, fmt } from './charts'
import { Cards, Panel, Tabs, Transport, usePlayer } from './player'
import { CSS } from './style'


const ROOT = '/assets/grid/'
const TESTS = { seen: 'Seen speeds', fast: 'Unseen fast balls', two: 'Two balls' }
const SPANS = [[25, '25 steps'], [50, '50 steps'], [0, 'whole run']]
const MAP = 150, GAP = 34  // map size and the space for its label

const GUIDE = [
  ['Input', 'the frame the cells read: +1 where the ball is, 0 elsewhere (no noise in tests)'],
  ['Target', 'cells the ball will enter within h steps (+1); all others are −1'],
  ['Estimate', 'each cell’s graded answer tanh(d): green toward +1, orange toward −1'],
  ['Surprise', 'max(0, |d| − 1): how far a cell’s drive overshoots what it learned'],
  ['Rings', 'where the ball is now, drawn on every map'],
  ['Traces', 'click to jump to that step; drag the ruler to zoom'],
]


/** Recordings are int8 arrays in base64, scaled by 100 (targets by 1). */
function decode(d) {
  const int8 = s => new Int8Array(Uint8Array.from(atob(s), ch => ch.charCodeAt(0)).buffer)
  const float = (s, scale) => Float32Array.from(int8(s), v => v / scale)
  return { ...d, x: float(d.x, d.scale), y: float(d.y, d.scale), s: float(d.s, d.scale),
    t: float(d.t, 1) }
}


/** One horizon's maps per step and the traces drawn beside them. */
function series(rec, k) {
  const n = rec.steps, N2 = rec.size * rec.size, H = rec.horizons.length
  const map = (a, i) => a.subarray((i * H + k) * N2, (i * H + k + 1) * N2)
  const out = { balls: new Float32Array(n), share: new Float32Array(n), on: new Float32Array(n),
    off: new Float32Array(n), surprise: new Float32Array(n) }
  for (let i = 0; i < n; i++) {
    const x = rec.x.subarray(i * N2, (i + 1) * N2), t = map(rec.t, i), y = map(rec.y, i)
    let on = 0, off = 0, hits = 0
    for (let j = 0; j < N2; j++) {
      if (t[j] > 0) { on += y[j]; hits++ } else off += y[j]
    }
    out.balls[i] = x.reduce((a, v) => a + (v > 0.5), 0)
    out.share[i] = hits / N2
    out.on[i] = hits ? on / hits : 0
    out.off[i] = off / (N2 - hits)
    out.surprise[i] = map(rec.s, i).reduce((a, v) => a + v, 0) / N2
  }
  return { ...out, map }
}


/** Replay of one recorded test run, with variant, test, and horizon pickers. */
export default function GridDashboard() {
  const [index, setIndex] = useState(null)
  const [pick, setPick] = useState({ variant: '2-shared', test: 'seen', k: 0 })
  const [rec, setRec] = useState(null)

  useEffect(() => { fetch(ROOT + 'index.json').then(r => r.json()).then(setIndex) }, [])
  useEffect(() => {
    let live = true
    fetch(`${ROOT}${pick.variant}-${pick.test}.json`).then(r => r.json())
      .then(d => live && setRec(decode(d)))
    return () => { live = false }
  }, [pick.variant, pick.test])

  const player = usePlayer(rec?.steps ?? 1, 1, 50, 4)
  const run = useMemo(() => rec && series(rec, pick.k), [rec, pick.k])
  const set = (key, value) => setPick(p => ({ ...p, [key]: value }))
  if (!index || !rec) return <div className="arlu"><p>Loading recordings…</p></div>

  const scores = index.find(o => `${o.frames}-${o.kind}` === pick.variant)
  const h = rec.horizons[pick.k]
  const state = <>
    <Panel player={player} name="x" title="balls on the grid" color="var(--arlu-y)"
      data={run.balls} lo={0} hi={2} unit="steps" />
    <Panel player={player} name="T" title="share of cells at +1" color="var(--arlu-v)"
      data={run.share} lo={0} hi={0.1} unit="steps" />
    <Panel player={player} name="y" title="mean estimate on +1 cells, on −1 cells (faint)"
      color="var(--arlu-R)" data={run.on} also={[run.off, 'var(--arlu-zneg)', 'off']} lo={-1}
      hi={1} mark={0} unit="steps" />
    <Panel player={player} name="s" title="mean surprise" color="var(--arlu-u)"
      data={run.surprise} lo={0} hi={0.2} unit="steps" />
  </>

  return (
    <div className="arlu">
      <style dangerouslySetInnerHTML={{ __html: CSS }} />
      <div className="arlu-row">
        <label>Variant <select value={pick.variant} onChange={e => set('variant', e.target.value)}>
          {index.map(o => <option key={`${o.frames}-${o.kind}`} value={`${o.frames}-${o.kind}`}>
            {o.frames} frame{o.frames > 1 ? 's' : ''}, {o.kind} weights</option>)}
        </select></label>
        <label>Test <select value={pick.test} onChange={e => set('test', e.target.value)}>
          {Object.entries(TESTS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select></label>
        <label>Horizon <select value={pick.k} onChange={e => set('k', +e.target.value)}>
          {rec.horizons.map((v, k) => <option key={v} value={k}>{v} step{v > 1 ? 's' : ''}</option>)}
        </select></label>
      </div>
      <Transport player={player} bands={[{ length: rec.steps, label: TESTS[pick.test] }]}
        spans={SPANS} speeds={[1, 30]} unit="steps" note={`${rec.size} × ${rec.size} cells`} />
      <div className="arlu-main">
        <Maps rec={rec} run={run} i={player.i} h={h} />
        <Tabs tabs={{ State: state, Scores: <Scores scores={scores} horizons={rec.horizons} /> }} />
      </div>
      <Cards guide={GUIDE} presets={[]} />
    </div>
  )
}


/** The four maps at the playhead, with rings where the ball is now. */
function Maps({ rec, run, i, h }) {
  const side = rec.size, N2 = side * side, x = rec.x.subarray(i * N2, (i + 1) * N2)
  const cell = MAP / side
  const maps = [
    ['Input', x, 'var(--arlu-y)', undefined, 1],
    [`Target, h = ${h}`, run.map(rec.t, i).map(v => (v + 1) / 2), 'var(--arlu-v)', undefined, 1],
    ['Estimate', run.map(rec.y, i), 'var(--arlu-R)', 'var(--arlu-zneg)', 1],
    ['Surprise', run.map(rec.s, i), 'var(--arlu-u)', undefined, 0.5],
  ]
  return (
    <svg viewBox={`0 0 ${2 * MAP + 20} ${2 * (MAP + GAP)}`} className="arlu-figure" role="img"
      aria-label="Input, target, estimate, and surprise maps at the playhead">
      {maps.map(([label, values, color, neg, max], m) => {
        const left = (m % 2) * (MAP + 20), top = Math.floor(m / 2) * (MAP + GAP) + GAP - 10
        return (
          <g key={label}>
            <text x={left} y={top - 8} className="arlu-label">{label}</text>
            <Grid x={left} y={top} size={MAP} side={side} values={values} color={color} neg={neg}
              max={max} gap={1} />
            {Array.from(x).map((v, j) => v > 0.5 && (
              <circle key={j} cx={left + (j % side + 0.5) * cell}
                cy={top + (Math.floor(j / side) + 0.5) * cell} r={cell * 0.45} fill="none"
                stroke="var(--arlu-y)" strokeWidth="1.5" />))}
          </g>
        )
      })}
    </svg>
  )
}


/** The variant's test scores, mean over seeds. */
function Scores({ scores, horizons }) {
  const mean = (h, key) => scores.cells.reduce((a, r) => a + r[h][key], 0) / scores.cells.length
  const sauc = name => scores.surprise[name].auc.reduce((a, v) => a + v, 0)
    / scores.surprise[name].auc.length
  return (
    <div className="arlu-stack">
      <table>
        <thead><tr><th>Horizon</th><th>Balanced accuracy</th><th>AUC</th></tr></thead>
        <tbody>{horizons.map(h => (
          <tr key={h}><td>{h}</td><td>{fmt(mean(h, 'bal'), 2)}</td><td>{fmt(mean(h, 'auc'), 2)}</td></tr>
        ))}</tbody>
      </table>
      <p>Surprise AUC, unseen against seen episodes: fast balls {fmt(sauc('fast'), 2)}, two balls{' '}
        {fmt(sauc('two'), 2)}. Chance is 0.50 for all scores.</p>
    </div>
  )
}
