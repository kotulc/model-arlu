/** The wiring of one circuit at the playhead: inputs on top, cells in a ring, the output below. */
import { useMemo } from 'react'
import { SIZE } from './circuit'
import { inputs } from './puzzles'


const RING = { cx: 200, cy: 222, rx: 152, ry: 104 }, OUT = [200, 388]
const SHOWN = 0.25  // weaker weights than this share of the largest are hidden until a cell is picked


/** The circuit living in slot m at step i. */
export function living(run, m, i) {
  return run.lives[m].findLast(life => life.from <= i).circuit
}


/** The delay of cell j of the circuit living in slot m at step i; a renewed cell draws a new one. */
function delay(run, m, i, j) {
  const { from, circuit } = run.lives[m].findLast(life => life.from <= i)
  return circuit.history.findLast(cell => cell.j === j && (!cell.age || from + cell.age <= i)).delay
}


/** Positions of the inputs now, the inputs one step ago, and the cells, for C inputs and T cells. */
function places(C, T) {
  const row = (from, to) => Array.from({ length: C }, (_, k) =>
    [from + (to - from) * (k + 1) / (C + 1), 44])
  const ring = Array.from({ length: T - 1 }, (_, j) => {
    const a = 2 * Math.PI * (j + 0.5) / (T - 1) - Math.PI / 2
    return [RING.cx + RING.rx * Math.cos(a), RING.cy + RING.ry * Math.sin(a)]
  })
  return { now: row(10, 200), last: row(200, 390), cells: [OUT, ...ring] }
}


/** One connection, curved by `bow`, or a loop when a cell reads itself. */
function curve([x0, y0], [x1, y1], bow) {
  if (x0 === x1 && y0 === y1) return `M ${x0 - 8} ${y0 - 12} c -16 -26 32 -26 16 0`
  const mx = (x0 + x1) / 2 - (y1 - y0) * bow, my = (y0 + y1) / 2 + (x1 - x0) * bow
  return `M ${x0} ${y0} Q ${mx} ${my} ${x1} ${y1}`
}


/** A circle filled by its value, labeled, and clickable when `onClick` is given. */
function Node({ at: [x, y], value, r, label, about, picked, onClick }) {
  return (
    <g className="arlu-node" data-picked={picked} onClick={onClick}>
      <circle cx={x} cy={y} r={r} style={{ fill: 'var(--arlu-body)' }} />
      <circle cx={x} cy={y} r={r} fill={value > 0 ? 'var(--arlu-w)' : 'var(--arlu-zneg)'}
        fillOpacity={Math.min(Math.abs(value), 1)} />
      <text x={x} y={y + 4}>{label}</text>
      <title>{about}</title>
    </g>
  )
}


/** Member m of a run at step i, drawn into 400 × 420. `pick` is a cell number or null. */
export function Wiring({ run, m = 0, i, pick, onPick, puzzle }) {
  const { C, M, W, stride } = run, circuit = living(run, m, i), T = circuit.T
  const spot = useMemo(() => places(C, T), [C, T]), snap = Math.floor(i / stride)
  const names = inputs(puzzle), picked = pick !== null && pick < T ? pick : null

  // Connections change only with the weight snapshots; row j holds what cell j reads, in the order
  // inputs, last inputs, last outputs, outputs now
  const lines = useMemo(() => {
    const w = run.w.subarray((snap * M + m) * W, (snap * M + m + 1) * W), wide = W / SIZE
    const top = w.reduce((a, v) => Math.max(a, Math.abs(v)), 1e-9), out = []
    for (let j = 0; j < T; j++) {
      for (let k = 0; k < wide; k++) {
        const v = w[j * wide + k], source = k < 2 * C ? null : (k - 2 * C) % SIZE
        const shown = picked === null ? Math.abs(v) >= SHOWN * top
          : picked === j || picked === source
        if (!v || !shown) continue
        const from = k < C ? spot.now[k] : k < 2 * C ? spot.last[k - C] : spot.cells[source]
        out.push(<path key={`${j}-${k}`} fill="none"
          d={curve(from, spot.cells[j], source === null ? 0 : 0.14)}
          stroke={v > 0 ? 'var(--arlu-w)' : 'var(--arlu-zneg)'}
          strokeWidth={0.6 + 3 * Math.abs(v) / top} strokeOpacity={0.25 + 0.6 * Math.abs(v) / top}
          strokeDasharray={k >= C && k < 2 * C + SIZE ? '5 4' : undefined} />)
      }
    }
    return out
  }, [run, m, snap, picked, T])

  const x = k => run.x[i * C + k], before = k => (i ? run.x[(i - 1) * C + k] : 0)
  const z = (i * M + m) * SIZE
  return (
    <g>
      <text x="105" y="16" textAnchor="middle" className="arlu-label">inputs now</text>
      <text x="295" y="16" textAnchor="middle" className="arlu-label">inputs 1 step ago</text>
      {lines}
      {spot.now.map((at, k) => <Node key={`n${k}`} at={at} r={15} value={names[k] ? x(k) : 0}
        label={names[k] ?? '–'} about={`input ${names[k] ?? 'not used'}`} />)}
      {spot.last.map((at, k) => <Node key={`l${k}`} at={at} r={15} value={names[k] ? before(k) : 0}
        label={names[k] ?? '–'} about={`input ${names[k] ?? 'not used'}, one step ago`} />)}
      {spot.cells.map((at, j) => <Node key={`c${j}`} at={at} r={j ? 15 : 20} value={run.z[z + j]}
        label={j ? `−${delay(run, m, i, j)}` : 'out'} picked={j === picked}
        onClick={() => onPick(j === picked ? null : j)}
        about={j ? `cell ${j}: also corrects what it did ${delay(run, m, i, j)} steps ago`
          : 'output cell: hears its own error'} />)}
    </g>
  )
}
