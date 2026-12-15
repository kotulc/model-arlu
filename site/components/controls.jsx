/** Experiment controls: icon buttons, parameter sliders, protocol editor, and timeline. */
import { useEffect, useState } from 'react'
import { CYCLE, pattern_at } from './arlu'
import { fmt } from './charts'


export const STIMULI = {
  off: 'Off (rest)', flash: 'Flash (whole field)', top: 'Top half', bottom: 'Bottom half',
  loom: 'Loom (expanding disk)',
  bar: 'Bar (sweeping)', dot: 'Dot (prey-like)', noise: 'Noise (random pixels)',
  cycle: 'Cycle (each in turn)',
}
const MAX_LENGTH = 4000  // seconds of simulated time per protocol

const ICONS = {
  play: 'M5 3.5v13l11-6.5z',
  pause: 'M5 3.5h3.5v13H5zM11.5 3.5H15v13h-3.5z',
  restart: 'M4 4v5h5M4.6 8.5A6.5 6.5 0 1 1 4 12',
  remove: 'M5 5l10 10M15 5L5 15',
  add: 'M10 4v12M4 10h12',
}


/** Square button holding one stroked or filled icon, labeled for screen readers. */
export function IconButton({ icon, label, onClick }) {
  const filled = icon === 'play' || icon === 'pause'
  return (
    <button className="arlu-icon" onClick={onClick} aria-label={label} title={label}>
      <svg viewBox="0 0 20 20" aria-hidden="true">
        <path d={ICONS[icon]} fill={filled ? 'currentColor' : 'none'}
          stroke={filled ? 'none' : 'currentColor'} strokeWidth="2" strokeLinecap="round"
          strokeLinejoin="round" />
      </svg>
    </button>
  )
}


/** A titled group of range sliders bound to keys of `values`. */
export function ParamGroup({ title, specs, values, onChange }) {
  return (
    <fieldset className="arlu-group">
      <legend>{title}</legend>
      {specs.map(([key, [sym, sub], label, min, max, scale]) => (
        <label key={key} className="arlu-slider" title={key}>
          <span><b>{sym}<sub>{sub}</sub></b> {label}</span>
          <input type="range" min="0" max="1000" value={to_pos(values[key], min, max, scale)}
            onChange={e => onChange(key, from_pos(+e.target.value, min, max, scale))} />
          <output>{fmt(values[key])}</output>
        </label>
      ))}
    </fieldset>
  )
}


/** Columns of a stimulus protocol: [block key, title, what it holds]. */
export const STIMULUS = [
  ['pattern', 'Stimulus', { options: STIMULI }],
  ['length', 'Length (s)', { min: 1, max: MAX_LENGTH, step: 10 }],
  ['onset', 'Offset (s)', { min: 0, max: 600, step: 0.5 }],
  ['duration', 'On (s)', { min: 0.1, max: 600, step: 0.5 }],
  ['period', 'Every (s)', { min: 0.5, max: 600, step: 1 }],
  ['amplitude', 'Amplitude', { min: 0, max: 2, step: 0.1 }],
]


/** Editable table of blocks, one per row; any valid edit replaces the whole protocol. `added` is
 * the block the add button appends. */
export function ProtocolEditor({ title = 'Stimulus protocol', blocks, onChange, columns = STIMULUS,
    added, max = MAX_LENGTH, unit = 's', note }) {
  const total = bs => bs.reduce((s, b) => s + b.length, 0)
  const edit = (i, key, value) => {
    const next = blocks.map((b, j) => (j === i ? { ...b, [key]: value } : b))
    if (total(next) <= max) onChange(next)
  }
  const field = (b, i, key, label, { options, check, ...limits }) => {
    if (check) return <input type="checkbox" checked={b[key]} aria-label={label}
      onChange={e => edit(i, key, e.target.checked)} />
    if (!options) return <NumberField value={b[key]} {...limits}
      onCommit={v => edit(i, key, v)} />
    return (
      <select value={b[key]} aria-label={label} onChange={e => edit(i, key, e.target.value)}>
        {Object.entries(options).map(([k, text]) => <option key={k} value={k}>{text}</option>)}
      </select>
    )
  }

  return (
    <fieldset className="arlu-group arlu-protocol">
      <legend>{title}</legend>
      <table>
        <thead><tr>{columns.map(([key, label]) => <th key={key}>{label}</th>)}<th /></tr></thead>
        <tbody>
          {blocks.map((b, i) => (
            <tr key={i}>
              {columns.map(([key, label, kind]) => <td key={key}>{field(b, i, key, label, kind)}</td>)}
              <td>
                {blocks.length > 1 && <IconButton icon="remove" label="Remove row"
                  onClick={() => onChange(blocks.filter((_, j) => j !== i))} />}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="arlu-protocol-foot">
        <IconButton icon="add" label="Add row" onClick={() => {
          if (total(blocks) + added.length <= max) onChange([...blocks, added])
        }} />
        <span>Total {total(blocks)} {unit} · {note}</span>
      </div>
    </fieldset>
  )
}


/** Number input that keeps partial typing (e.g. "0.") and commits only valid values. */
function NumberField({ value, min, max, step, onCommit }) {
  const [draft, setDraft] = useState(String(value))
  useEffect(() => setDraft(String(value)), [value])

  return (
    <input type="number" min={min} max={max} step={step} value={draft}
      onChange={e => {
        const v = +e.target.value
        setDraft(e.target.value)
        if (e.target.value !== '' && v >= min && v <= max) onCommit(v)
      }}
      onBlur={() => setDraft(String(value))} />
  )
}


/** Timeline bands of a stimulus protocol: one mark per presentation, tinted by pattern in a cycle. */
export function stimulus_bands(blocks) {
  return blocks.map(b => {
    const off = b.pattern === 'off', from = b.onset ? ` from ${b.onset} s` : '', marks = []
    for (let t = b.onset; !off && t < b.length; t += b.period) {
      marks.push([t, Math.min(b.duration, b.length - t), pattern_at(b.pattern, t, b.period, b.onset)])
    }
    const label = off ? 'off' : <>{`${b.pattern} · every ${b.period} s${from}`}
      {b.pattern === 'cycle' && CYCLE.map(p => <em key={p}><i data-p={p} />{p}</em>)}</>
    return { label, length: b.length, off, marks }
  })
}


/**
 * Timeline: labels over a lane of bands {label, length, off, marks: [[from, width, tint]]}, a time
 * ruler beneath, and a playhead. Click or drag anywhere to seek.
 */
export function Timeline({ bands, T, time, onSeek, view, onView, unit = 's' }) {
  const pct = t => `${(100 * t / T).toFixed(3)}%`
  const at = e => {
    const r = e.currentTarget.getBoundingClientRect()
    return Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1) * T
  }
  const seek = e => onSeek(at(e))

  // Dragging along the ruler selects the interval to show; a click clears it
  const [drag, setDrag] = useState(null)
  const brush = {
    onPointerDown: e => {
      e.stopPropagation(); e.currentTarget.setPointerCapture(e.pointerId)
      setDrag([at(e), at(e)])
    },
    onPointerMove: e => { e.stopPropagation(); drag && setDrag([drag[0], at(e)]) },
    onPointerUp: e => {
      e.stopPropagation()
      if (drag) onView([Math.min(...drag), Math.max(...drag)])
      setDrag(null)
    },
  }
  const shown = drag ? [Math.min(...drag), Math.max(...drag)] : view

  // Labels above the lane, a band per block, and its marks
  let start = 0
  const labels = [], blocks = [], marks = []
  bands.forEach((b, i) => {
    const at = { left: pct(start), width: pct(b.length) }
    labels.push(<span key={i} style={at}>{b.label}</span>)
    blocks.push(<div key={i} className="arlu-tl-block" data-off={b.off || undefined} style={at} />)
    for (const [from, width, tint] of b.marks ?? []) {
      marks.push(<i key={`${i}-${from}`} data-p={tint}
        style={{ left: pct(start + from), width: pct(width) }} />)
    }
    start += b.length
  })

  // Ruler ticks at a round step, about eight across
  const step = nice_step(T / 8), ticks = []
  for (let t = 0; t <= T + 1e-9; t += step) {
    const last = t + step > T + 1e-9
    ticks.push(<span key={t} style={{ left: pct(t) }}>{+t.toPrecision(4)}{last && ` ${unit}`}</span>)
  }

  return (
    <div className="arlu-timeline" role="slider" aria-label="Playback time" tabIndex={0}
      aria-valuemin={0} aria-valuemax={T} aria-valuenow={Math.round(time)}
      onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); seek(e) }}
      onPointerMove={e => e.buttons && seek(e)}>
      <div className="arlu-tl-labels">{labels}</div>
      <div className="arlu-tl-lane">
        {blocks}
        <div className="arlu-tl-marks">{marks}</div>
        <div className="arlu-tl-fill" style={{ width: pct(time) }} />
        {shown && <div className="arlu-tl-view"
          style={{ left: pct(shown[0]), width: pct(shown[1] - shown[0]) }} />}
      </div>
      <div className="arlu-tl-ruler" title="Drag to zoom the plots; click to show all"
        {...brush}>{ticks}</div>
      <div className="arlu-tl-head" style={{ left: pct(time) }} />
    </div>
  )
}


/** Smallest 1, 2, or 5 × 10^k at or above x. */
function nice_step(x) {
  const k = 10 ** Math.floor(Math.log10(x)), f = x / k
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * k
}


/** Slider position (0–1000) to value, linear or logarithmic. */
export function from_pos(pos, min, max, scale) {
  const f = pos / 1000
  return +(scale === 'log' ? min * (max / min) ** f : min + (max - min) * f).toPrecision(3)
}


/** Value to slider position (0–1000), linear or logarithmic. */
export function to_pos(v, min, max, scale) {
  const f = scale === 'log' ? Math.log(v / min) / Math.log(max / min) : (v - min) / (max - min)
  return Math.round(1000 * Math.min(Math.max(f, 0), 1))
}
