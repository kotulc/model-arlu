/** SVG chart primitives for the ARLU experiment: full-run traces, pixel grids, number format. */
import { useMemo, useState } from 'react'


/**
 * Whole-run line trace scaled to [min, max] inside a box, with a playhead at `cursor`.
 * Hover shows the value and time; clicking calls onSeek(index). `area` shades down to zero;
 * `faint` draws a light line.
 */
export function Trace({ x, y, w, h, data, min = 0, max = 1, color, cursor, dt = 1, t0 = 0, onSeek,
    clip, area, faint, unit = 's' }) {
  const [hover, setHover] = useState(null)
  const n = data.length
  const px = i => x + w * i / Math.max(n - 1, 1)
  const py = v => y + h * (1 - Math.min(Math.max((v - min) / (max - min), 0), 1))
  const points = useMemo(() => envelope(data, w, px, py), [data, w, min, max, x, y, h])
  const zero = py(0)

  // Map the pointer to the nearest sample index
  const index = e => {
    const r = e.currentTarget.getBoundingClientRect()
    return Math.round(Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1) * (n - 1))
  }
  const tip = hover !== null && n > 0

  return (
    <g className="arlu-trace">
      <line x1={x} x2={x + w} y1={zero} y2={zero} className="arlu-baseline" />
      <g clipPath={clip}>
        {area && <polygon points={`${x},${zero} ${points} ${x + w},${zero}`} fill={color}
          fillOpacity="0.14" />}
        <polyline points={points} fill="none" stroke={color} strokeWidth="1.75"
          strokeLinejoin="round" strokeOpacity={faint ? 0.35 : 1} />
      </g>
      {cursor !== undefined && n > 0 && (
        <line x1={px(cursor)} x2={px(cursor)} y1={y} y2={y + h} className="arlu-playhead" />
      )}
      {tip && (
        <g pointerEvents="none">
          <line x1={px(hover)} x2={px(hover)} y1={y} y2={y + h} className="arlu-crosshair" />
          <circle cx={px(hover)} cy={py(data[hover])} r="3.5" fill={color} className="arlu-ring" />
          <text x={px(hover) + (hover > n / 2 ? -5 : 5)} y={y + 11}
            textAnchor={hover > n / 2 ? 'end' : 'start'} className="arlu-tip">
            {fmt(data[hover])} · {(t0 + hover * dt).toFixed(dt < 1 ? 1 : 0)} {unit}
          </text>
        </g>
      )}
      <rect x={x} y={y} width={w} height={h} fill="transparent" style={{ cursor: 'pointer' }}
        onPointerMove={e => setHover(index(e))} onPointerLeave={() => setHover(null)}
        onClick={e => onSeek && onSeek(index(e))} />
    </g>
  )
}


/** Min/max per pixel column, so brief pulses survive when samples outnumber pixels. */
function envelope(data, w, px, py) {
  const n = data.length, cols = Math.max(1, Math.min(n, Math.round(w)))
  const out = []

  for (let c = 0; c < cols; c++) {
    const a = Math.floor(c * n / cols), b = Math.max(a + 1, Math.floor((c + 1) * n / cols))
    let lo = Infinity, hi = -Infinity
    for (let i = a; i < b; i++) { lo = Math.min(lo, data[i]); hi = Math.max(hi, data[i]) }
    const xc = px((a + b - 1) / 2).toFixed(1)
    out.push(`${xc},${py(hi).toFixed(1)}`)
    if (lo !== hi) out.push(`${xc},${py(lo).toFixed(1)}`)
  }
  return out.join(' ')
}


/**
 * Square grid of side * side cells; each cell's opacity encodes |value| / max, in `color` for
 * positive values and `neg` for negative ones (diverging maps).
 * Cells without a value are left out. With base=false empty cells are not drawn and filled cells get
 * an opacity floor, so the grid can overlay an illustration and stay legible.
 */
export function Grid({ x, y, size, side, values, max = 1, color, neg, gap = 2, base = true }) {
  const cell = size / side, cells = []

  for (let r = 0; r < side; r++) {
    for (let c = 0; c < side; c++) {
      if (values[r * side + c] === undefined) continue
      const raw = values[r * side + c] / (max || 1)
      const v = neg ? Math.abs(raw) : raw
      const box = { x: x + c * cell + gap / 2, y: y + r * cell + gap / 2,
        width: cell - gap, height: cell - gap, rx: Math.min(2, cell / 6) }
      cells.push(
        <g key={r * side + c}>
          {base && <rect {...box} className="arlu-cell" />}
          {v > 0 && <rect {...box} fill={raw < 0 ? neg : color}
            fillOpacity={base ? Math.min(v, 1) : 0.35 + 0.65 * Math.min(v, 1)} />}
        </g>
      )
    }
  }
  return <g>{cells}</g>
}


/** Largest value, or largest magnitude when `signed`, in an array (0 if empty). */
export function peak(a, signed = false) {
  let m = 0
  for (const v of a) if ((signed ? Math.abs(v) : v) > m) m = signed ? Math.abs(v) : v
  return m
}


/** Compact number format for readouts; magnitudes below 1e-6 read as 0. */
export function fmt(v, digits = 3) {
  const a = Math.abs(v)
  if (a < 1e-6) return '0'
  return a >= 1e-3 && a < 1e4 ? +v.toPrecision(digits) + '' : v.toExponential(1)
}
