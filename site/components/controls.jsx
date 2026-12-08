/** Experiment controls: icon buttons, parameter sliders, protocol editor, and timeline. */
import { useEffect, useState } from 'react'
import { CYCLE, pattern_at } from './arlu'
import { block } from './presets'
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


/** Editable table of stimulus blocks; any valid edit replaces the whole protocol. */
export function ProtocolEditor({ blocks, onChange }) {
  const total = blocks.reduce((s, b) => s + b.length, 0)
  const edit = (i, key, value) => {
    const next = blocks.map((b, j) => (j === i ? { ...b, [key]: value } : b))
    if (next.reduce((s, b) => s + b.length, 0) <= MAX_LENGTH) onChange(next)
  }
  const field = (i, key, min, max, step) => (
    <NumberField value={blocks[i][key]} min={min} max={max} step={step}
      onCommit={v => edit(i, key, v)} />
  )

  return (
    <fieldset className="arlu-group arlu-protocol">
      <legend>Stimulus protocol</legend>
      <table>
        <thead>
          <tr><th>Stimulus</th><th>Length (s)</th><th>Offset (s)</th><th>On (s)</th>
            <th>Every (s)</th><th>Amplitude</th><th /></tr>
        </thead>
        <tbody>
          {blocks.map((b, i) => (
            <tr key={i}>
              <td>
                <select value={b.pattern} aria-label="Stimulus"
                  onChange={e => edit(i, 'pattern', e.target.value)}>
                  {Object.entries(STIMULI).map(([k, label]) => (
                    <option key={k} value={k}>{label}</option>
                  ))}
                </select>
              </td>
              <td>{field(i, 'length', 1, MAX_LENGTH, 10)}</td>
              <td>{field(i, 'onset', 0, 600, 0.5)}</td>
              <td>{field(i, 'duration', 0.1, 600, 0.5)}</td>
              <td>{field(i, 'period', 0.5, 600, 1)}</td>
              <td>{field(i, 'amplitude', 0, 2, 0.1)}</td>
              <td>
                {blocks.length > 1 && <IconButton icon="remove" label="Remove block"
                  onClick={() => onChange(blocks.filter((_, j) => j !== i))} />}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="arlu-protocol-foot">
        <IconButton icon="add" label="Add block" onClick={() => {
          if (total + 100 <= MAX_LENGTH) onChange([...blocks, block('off', 100)])
        }} />
        <span>
          Total {total} s · stimulus shown for “On” seconds every “Every” seconds, starting
          “Offset” seconds into the block; Cycle advances to the next stimulus each time.
        </span>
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


/**
 * Protocol timeline: block labels over a lane of blocks with one mark per stimulus presentation
 * (tinted by pattern in a cycle), a time
 * ruler beneath, and a playhead. Click or drag anywhere to seek.
 */
export function Timeline({ blocks, T, time, onSeek, view, onView }) {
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

  // Block labels above the lane, block bands, and one mark per presentation tinted by pattern
  let start = 0
  const labels = [], bands = [], marks = []
  blocks.forEach((b, i) => {
    const off = b.pattern === 'off', at = { left: pct(start), width: pct(b.length) }
    const from = b.onset ? ` from ${b.onset} s` : ''
    labels.push(
      <span key={i} style={at}>
        {off ? 'off' : `${b.pattern} · every ${b.period} s${from}`}
        {b.pattern === 'cycle' && CYCLE.map(p => <em key={p}><i data-p={p} />{p}</em>)}
      </span>
    )
    bands.push(<div key={i} className="arlu-tl-block" data-off={off || undefined} style={at} />)
    for (let t = b.onset ?? 0; !off && t < b.length; t += b.period) {
      marks.push(<i key={`${i}-${t}`} data-p={pattern_at(b.pattern, t, b.period, b.onset)}
        style={{ left: pct(start + t), width: pct(Math.min(b.duration, b.length - t)) }} />)
    }
    start += b.length
  })

  // Ruler ticks at a round step, about eight across
  const step = nice_step(T / 8), ticks = []
  for (let t = 0; t <= T + 1e-9; t += step) {
    const last = t + step > T + 1e-9
    ticks.push(<span key={t} style={{ left: pct(t) }}>{+t.toPrecision(4)}{last && ' s'}</span>)
  }

  return (
    <div className="arlu-timeline" role="slider" aria-label="Playback time" tabIndex={0}
      aria-valuemin={0} aria-valuemax={T} aria-valuenow={Math.round(time)}
      onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); seek(e) }}
      onPointerMove={e => e.buttons && seek(e)}>
      <div className="arlu-tl-labels">{labels}</div>
      <div className="arlu-tl-lane">
        {bands}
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
