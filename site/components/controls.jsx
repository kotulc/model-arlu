/** Experiment controls: icon buttons, parameter sliders, protocol editor, and timeline. */
import { useEffect, useState } from 'react'
import { block } from './presets'
import { fmt } from './charts'


export const STIMULI = {
  off: 'Off (rest)', flash: 'Flash (whole field)', loom: 'Loom (expanding disk)',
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
      <legend>Protocol</legend>
      <table>
        <thead>
          <tr><th>Stimulus</th><th>Length (s)</th><th>On (s)</th><th>Every (s)</th>
            <th>Amplitude</th><th /></tr>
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
              <td>{field(i, 'duration', 0.1, 60, 0.5)}</td>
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
          Total {total} s · stimulus shown for “On” seconds every “Every” seconds;
          Cycle advances to the next stimulus each time.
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


/** Protocol timeline: block segments with presentation ticks; click or drag to seek. */
export function Timeline({ blocks, T, time, onSeek }) {
  const W = 1000, H = 34
  const sx = t => W * t / T
  const seek = e => {
    const r = e.currentTarget.getBoundingClientRect()
    onSeek(Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1) * T)
  }

  let start = 0
  const parts = blocks.map((b, i) => {
    const x0 = sx(start), x1 = sx(start + b.length), ticks = []
    if (b.pattern !== 'off') {
      for (let t = 0; t < b.length; t += b.period) {
        ticks.push(<rect key={t} x={sx(start + t)} y={20} height={8}
          width={Math.max(sx(Math.min(b.duration, b.length - t)), 1)} />)
      }
    }
    start += b.length
    return (
      <g key={i}>
        <rect x={x0 + 1} y={2} width={Math.max(x1 - x0 - 2, 1)} height={30} rx="4"
          className="arlu-segment" />
        <text x={x0 + 8} y={15} className="arlu-axis">{b.pattern}</text>
        <g className="arlu-ticks">{ticks}</g>
      </g>
    )
  })

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="arlu-timeline"
      onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); seek(e) }}
      onPointerMove={e => e.buttons && seek(e)} role="slider" aria-label="Playback time"
      aria-valuemin={0} aria-valuemax={T} aria-valuenow={time}>
      {parts}
      <line x1={sx(time)} x2={sx(time)} y1={0} y2={H} className="arlu-playhead" />
    </svg>
  )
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
