/**
 * Population replay: loads a recording written by scripts/population.py and plays it back: the
 * stimulus, a firing raster and population traces per layer, first-layer receptive fields, and
 * each cell's parameters against its behavior.
 */
import { useEffect, useMemo, useReducer, useRef, useState } from 'react'
import { SIDE, frame, pattern_at, phase_at } from './arlu'
import { Grid, Trace, fmt, peak } from './charts'
import { IconButton, Timeline, from_pos, stimulus_bands, to_pos } from './controls'
import { CSS } from './style'


const ROOT = '/assets/populations/'
const SPANS = [[60, '1 min'], [300, '5 min'], [0, 'whole run']]
const ORDERS = [['index', 'cell number'], ['b', 'bias b'], ['rate', 'firing share']]
const XS = [['b', 'bias b'], ['rho', 'ρ'], ['c_a', 'cₐ'], ['tau', 'τ'], ['beta', 'β'],
  ['lam', 'λ'], ['kappa', 'κ']]
const YS = [['rate', 'firing share'], ['spont', 'firing share at rest'],
  ['period', 'episode period (s)'], ['cv', 'interval CV']]


export default function Population() {
  const [index, setIndex] = useState([])
  const [name, setName] = useState(null)
  const [rec, setRec] = useState(null)
  const [span, setSpan] = useState(300)
  const [view, setView] = useState(null)
  const [order, setOrder] = useState('index')
  const [axes, setAxes] = useState({ x: 'b', y: 'rate' })
  const [pick, setPick] = useState(null)  // [layer, cell] or null
  const clock = useRef({ t: 0, on: false, speed: 20 })
  const [, redraw] = useReducer(n => n + 1, 0)

  // Recording list, then the chosen recording
  useEffect(() => {
    fetch(ROOT + 'index.json').then(r => r.json()).then(list => {
      setIndex(list)
      setName(list[0]?.name)
    })
  }, [])
  useEffect(() => {
    if (!name) return
    let live = true
    fetch(ROOT + name + '.json').then(r => r.json()).then(d => {
      if (!live) return
      setRec(decode(d)); setView(null); setPick(null)
      Object.assign(clock.current, { t: 0, on: false })
    })
    return () => { live = false }
  }, [name])

  // Playback: advance by wall time × speed, stopping at the end of the shown interval
  const end = useRef(0)
  useEffect(() => {
    let raf, last = performance.now()
    const tick = now => {
      const c = clock.current
      if (c.on && end.current) {
        c.t = Math.min(c.t + Math.min(Math.max(now - last, 0), 50) / 1000 * c.speed, end.current)
        if (c.t >= end.current) c.on = false
        redraw()
      }
      last = now
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [])

  if (!rec) return <div className="arlu"><style dangerouslySetInnerHTML={{ __html: CSS + POP }} />
    <p>Loading recordings…</p></div>

  const c = clock.current, time = Math.min(c.t, rec.T)
  const i = Math.max(0, Math.min(rec.n - 1, Math.floor(time / rec.dt)))
  const [ta, tb] = view ?? [0, rec.T]
  end.current = tb

  // Samples shown: the zoomed interval, else `span` seconds around the playhead
  const width = span ? Math.min(Math.round(span / rec.dt), rec.n) : rec.n
  const from = Math.max(0, Math.min(i - Math.floor(width / 2), rec.n - width))
  const range = view ? [Math.floor(ta / rec.dt), Math.min(Math.ceil(tb / rec.dt), rec.n)]
    : [from, from + width]

  const seek = t => { c.t = t; redraw() }
  const toggle = () => { if (c.t >= tb) c.t = ta; c.on = !c.on; redraw() }
  const zoom = ([a, b]) => {
    const tiny = b - a < rec.T / 100
    setView(tiny ? null : [a, b])
    if (!tiny && (c.t < a || c.t > b)) c.t = a
  }

  return (
    <div className="arlu">
      <style dangerouslySetInnerHTML={{ __html: CSS + POP }} />

      <div className="pop-head">
        <label>Recording
          <select value={name} onChange={e => setName(e.target.value)}>
            {index.map(r => <option key={r.name} value={r.name}>{r.title}</option>)}
          </select>
        </label>
        <p>{rec.about} <span className="pop-meta">{rec.T} s at {rec.h} s steps, sampled every
          {' '}{rec.dt} s; recorded in {rec.seconds} s on {rec.device}.</span></p>
      </div>

      <div className="pop-tiles">
        {rec.layers.map((L, k) => <Tiles key={k} layer={L} k={k} />)}
      </div>

      <div className="arlu-transport">
        <Timeline bands={stimulus_bands(rec.blocks)} T={rec.T} time={time} onSeek={seek} view={view}
          onView={zoom} />
        <IconButton icon={c.on ? 'pause' : 'play'} label={c.on ? 'Pause' : 'Play'}
          onClick={toggle} />
        <IconButton icon="restart" label="Restart" onClick={() => seek(ta)} />
        {view && <button className="arlu-unzoom" onClick={() => zoom([0, 0])}>Show all</button>}
        <span className="arlu-time">{time.toFixed(1)} / {rec.T} s</span>
        <label className="arlu-window">window
          <select value={span} onChange={e => setSpan(+e.target.value)}>
            {SPANS.map(([v, label]) => <option key={v} value={v}>{label}</option>)}
          </select>
        </label>
        <label className="arlu-window">rows by
          <select value={order} onChange={e => setOrder(e.target.value)}>
            {ORDERS.map(([v, label]) => <option key={v} value={v}>{label}</option>)}
          </select>
        </label>
        <label className="arlu-speed">speed
          <input type="range" min="0" max="1000" value={to_pos(c.speed, 1, 300, 'log')}
            onChange={e => { c.speed = from_pos(+e.target.value, 1, 300, 'log'); redraw() }} />
          <span>{fmt(c.speed, 2)}×</span>
        </label>
      </div>

      <div className="pop-main">
        <div className="arlu-stack">
          <Stimulus blocks={rec.blocks} t={time} />
          <Fields fields={rec.fields} t={time} />
        </div>
        <div className="arlu-stack">
          {rec.layers.map((L, k) => (
            <LayerView key={k} layer={L} k={k} rec={rec} i={i} range={range} order={order}
              pick={pick && pick[0] === k ? pick[1] : null} onSeek={s => seek(s * rec.dt)} />
          ))}
        </div>
      </div>

      <section className="pop-cells">
        <h3>Cells: parameters against behavior</h3>
        <div className="pop-axes">
          <label>x <select value={axes.x} onChange={e => setAxes(a => ({ ...a, x: e.target.value }))}>
            {XS.map(([v, label]) => <option key={v} value={v}>{label}</option>)}</select></label>
          <label>y <select value={axes.y} onChange={e => setAxes(a => ({ ...a, y: e.target.value }))}>
            {YS.map(([v, label]) => <option key={v} value={v}>{label}</option>)}</select></label>
          <span>One dot per cell; click one to trace it above. Pacemakers have b above 1.</span>
        </div>
        <div className="pop-scatters">
          {rec.layers.map((L, k) => (
            <Scatter key={k} layer={L} k={k} axes={axes}
              pick={pick && pick[0] === k ? pick[1] : null} onPick={j => setPick([k, j])} />
          ))}
        </div>
      </section>
    </div>
  )
}


/** Decode a recording: rasters (samples × cells, 0–255), population rate and synchrony per
 * sample, and receptive-field snapshots. */
function decode(d) {
  const bytes = s => Uint8Array.from(atob(s), ch => ch.charCodeAt(0))
  const per_sample = (values, window) => Float32Array.from({ length: d.n },
    (_, s) => values[Math.floor(s * d.dt / window)] ?? 0)
  const layers = d.layers.map(L => {
    const raster = bytes(L.raster), M = L.cells, pop = new Float32Array(d.n)
    for (let s = 0; s < d.n; s++) {
      let sum = 0
      for (let j = 0; j < M; j++) sum += raster[s * M + j]
      pop[s] = sum / (255 * M)
    }
    return { ...L, raster, pop, sync_s: per_sample(L.sync_residual, d.sync_window) }
  })
  const f = d.fields, raw = bytes(f.data)
  return { ...d, layers, fields: { ...f, data: new Int8Array(raw.buffer) } }
}


/** Summary tiles for one layer. */
function Tiles({ layer, k }) {
  const med = a => { const v = a.filter(x => x !== null).sort((p, q) => p - q)
    return v.length ? v[Math.floor(v.length / 2)] : NaN }
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length
  const pace = layer.params.b.filter(b => b > 1).length
  const tiles = [['cells', layer.cells, `${pace} pacemakers`],
    ['firing share', fmt(mean(layer.rate), 2), `${fmt(mean(layer.spont), 2)} at rest`],
    ['synchrony χ', fmt(med(layer.sync_residual), 2), 'median, stimulus-locked part removed'],
    ['interval CV', fmt(med(layer.cv), 2), `median; period ${fmt(med(layer.period), 2)} s`]]
  return (
    <div className="pop-tile-row">
      <b>Layer {k + 1}</b>
      {tiles.map(([label, value, note]) => (
        <div key={label} className="pop-tile"><span>{label}</span><strong>{value}</strong>
          <em>{note}</em></div>
      ))}
    </div>
  )
}


/** Stimulus frame at time t (noise frames are redrawn, not the recorded ones). */
function Stimulus({ blocks, t }) {
  let start = 0, block = blocks.at(-1)
  for (const b of blocks) { if (t < start + b.length) { block = b; break } start += b.length }
  const local = t - start, phase = phase_at(local, block.duration, block.period, block.onset)
  const pattern = phase === null ? 'off' : pattern_at(block.pattern, local, block.period,
    block.onset)
  const values = pattern === 'off' ? new Float64Array(SIDE * SIDE) : frame(pattern, phase)
  return (
    <figure className="arlu-panel">
      <figcaption><b>x</b> stimulus <span className="arlu-now">{pattern}</span></figcaption>
      <svg viewBox="0 0 128 128" className="arlu-screen pop-stim">
        <rect x="0" y="0" width="128" height="128" rx="6" />
        <Grid x={4} y={4} size={120} side={SIDE} values={values} color="#fff" gap={1.5} />
      </svg>
    </figure>
  )
}


/** First-layer receptive fields: each cell's input weights at the snapshot before t. */
function Fields({ fields, t }) {
  const N = SIDE * SIDE, K = fields.data.length / (fields.cells * N)
  const k = Math.min(K - 1, Math.floor(t / fields.every))
  const snap = fields.data.subarray(k * fields.cells * N, (k + 1) * fields.cells * N)
  const top = peak(snap, true) || 1, cols = 8, size = 36, gap = 4
  const rows = Math.ceil(fields.cells / cols)

  // Redrawn only when the snapshot changes
  const maps = useMemo(() => Array.from({ length: fields.cells }, (_, j) => (
    <Grid key={j} x={(j % cols) * (size + gap)} y={Math.floor(j / cols) * (size + gap)}
      size={size} side={SIDE} gap={0.5} max={top} color="var(--arlu-w)"
      neg="var(--arlu-zneg)" values={snap.subarray(j * N, (j + 1) * N)} />
  )), [fields, k])
  return (
    <figure className="arlu-panel">
      <figcaption><b>w</b> layer 1 input weights, first {fields.cells} cells
        <span className="arlu-now">{fmt(k * fields.every)} s</span></figcaption>
      <svg viewBox={`0 0 ${cols * (size + gap)} ${rows * (size + gap)}`}>{maps}</svg>
      <p>Purple excitatory, orange inhibitory; shared scale ±{fmt(top / 127 * fields.scale, 2)};
        snapshot every {fields.every} s</p>
    </figure>
  )
}


/** One layer: raster of every cell's firing over `range`, population rate, synchrony, and
 * the picked cell's rate. */
function LayerView({ layer, k, rec, i, range, order, pick, onSeek }) {
  const [a, b] = range, dt = rec.dt, inside = i >= a && i < b
  const W = 600, plot = { x: 0, w: W, dt, t0: a * dt, onSeek: s => onSeek(s + a) }
  const cell = pick === null ? null : Float32Array.from({ length: b - a },
    (_, s) => layer.raster[(a + s) * layer.cells + pick] / 255)
  return (
    <figure className="arlu-panel">
      <figcaption>
        <span className="arlu-swatch" style={{ background: 'var(--arlu-y)' }} />
        <b>Layer {k + 1}</b> firing of {layer.cells} cells
        <span className="arlu-now">population {fmt(layer.pop[i], 2)} · χ {fmt(layer.sync_s[i], 2)}
        </span>
      </figcaption>
      <Raster layer={layer} range={range} order={order} pick={pick}
        cursor={inside ? (i - a) / (b - a) : null} onSeek={f => onSeek(Math.floor(f * (b - a)))} />
      <svg viewBox={`0 0 ${W} 96`}>
        <Trace {...plot} y={2} h={42} data={layer.pop.subarray(a, b)} color="var(--arlu-y)"
          max={Math.max(0.05, peak(layer.pop))} cursor={inside ? i - a : undefined} area />
        <Trace {...plot} y={52} h={42} data={layer.sync_s.subarray(a, b)} color="var(--arlu-d)"
          cursor={inside ? i - a : undefined} />
        {cell && <Trace {...plot} y={2} h={42} data={cell} color="var(--arlu-u)" faint />}
      </svg>
      <p>
        <span className="pop-key" style={{ background: 'var(--arlu-y)' }} /> population firing
        share (top, to {fmt(Math.max(0.05, peak(layer.pop)), 2)})
        {cell && <> · <span className="pop-key" style={{ background: 'var(--arlu-u)' }} /> cell
          {' '}{pick}</>}
        {' '}· <span className="pop-key" style={{ background: 'var(--arlu-d)' }} /> synchrony χ
        per {rec.sync_window} s, stimulus-locked part removed (bottom, 0–1)
      </p>
    </figure>
  )
}


/** Canvas raster: one row per cell (in `order`), one column per pixel of `range`, shaded by
 * the largest firing share in that column; click to seek. */
function Raster({ layer, range, order, pick, cursor, onSeek }) {
  const ref = useRef(null), M = layer.cells, W = 600
  const rows = useMemo(() => {
    const key = order === 'b' ? layer.params.b : layer.rate, all = [...Array(M).keys()]
    return order === 'index' ? all : all.sort((p, q) => key[q] - key[p])
  }, [layer, order])

  useEffect(() => {
    const canvas = ref.current, ctx = canvas.getContext('2d'), img = ctx.createImageData(W, M)
    const [r, g, bl] = rgb(getComputedStyle(canvas).getPropertyValue('--arlu-y'))
    const [a, b] = range, n = b - a
    for (let col = 0; col < W; col++) {
      const s0 = a + Math.floor(col * n / W), s1 = Math.max(s0 + 1, a + Math.floor((col + 1) * n / W))
      rows.forEach((j, row) => {
        let v = 0
        for (let s = s0; s < s1; s++) v = Math.max(v, layer.raster[s * M + j])
        const at = 4 * (row * W + col)
        img.data[at] = r; img.data[at + 1] = g; img.data[at + 2] = bl; img.data[at + 3] = v
      })
    }
    ctx.putImageData(img, 0, 0)
  }, [layer, range[0], range[1], rows])

  const mark = pick === null ? null : rows.indexOf(pick)
  return (
    <div className="pop-raster" style={{ height: `${Math.min(Math.max(M * 2, 120), 360)}px` }}
      onClick={e => { const box = e.currentTarget.getBoundingClientRect()
        onSeek((e.clientX - box.left) / box.width) }}>
      <canvas ref={ref} width={W} height={M} />
      {cursor !== null && <i className="pop-head-line" style={{ left: `${100 * cursor}%` }} />}
      {mark !== null && <i className="pop-row" style={{ top: `${100 * (mark + 0.5) / M}%` }} />}
    </div>
  )
}


/** One dot per cell: parameter `axes.x` (log scale) against behavior `axes.y`. */
function Scatter({ layer, k, axes, pick, onPick }) {
  const xs = layer.params[axes.x], ys = layer[axes.y]
  const W = 320, H = 220, pad = { l: 40, r: 10, t: 10, b: 34 }
  const finite = ys.filter(v => v !== null)
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)], y1 = Math.max(...finite, 1e-9)
  const px = v => pad.l + (W - pad.l - pad.r) * (x1 > x0 ? Math.log(v / x0) / Math.log(x1 / x0) : 0.5)
  const py = v => H - pad.b - (H - pad.t - pad.b) * v / y1
  const xl = XS.find(([v]) => v === axes.x)[1], yl = YS.find(([v]) => v === axes.y)[1]
  return (
    <figure className="arlu-panel">
      <figcaption><b>Layer {k + 1}</b> {yl} against {xl}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`}>
        <line x1={pad.l} x2={W - pad.r} y1={H - pad.b} y2={H - pad.b} className="arlu-baseline" />
        <line x1={pad.l} x2={pad.l} y1={pad.t} y2={H - pad.b} className="arlu-baseline" />
        {axes.x === 'b' && x0 < 1 && x1 > 1 && <line x1={px(1)} x2={px(1)} y1={pad.t}
          y2={H - pad.b} className="arlu-mark" />}
        <text x={pad.l} y={H - 18} className="arlu-axis">{fmt(x0, 2)}</text>
        <text x={W - pad.r} y={H - 18} textAnchor="end" className="arlu-axis">{fmt(x1, 2)}</text>
        <text x={(pad.l + W) / 2} y={H - 4} textAnchor="middle" className="arlu-axis">
          {xl} (log)</text>
        <text x={pad.l - 6} y={pad.t + 10} textAnchor="end" className="arlu-axis">{fmt(y1, 2)}</text>
        <text x={pad.l - 6} y={H - pad.b} textAnchor="end" className="arlu-axis">0</text>
        {xs.map((x, j) => ys[j] === null ? null : (
          <circle key={j} cx={px(x)} cy={py(ys[j])} r={pick === j ? 6 : 4}
            fill={pick === j ? 'var(--arlu-u)' : 'var(--arlu-y)'} fillOpacity={0.75}
            className="arlu-ring" style={{ cursor: 'pointer' }} onClick={() => onPick(j)}>
            <title>{`cell ${j}: ${xl} ${fmt(x)}, ${yl} ${fmt(ys[j])}`}</title>
          </circle>
        ))}
      </svg>
    </figure>
  )
}


/** Hex color to [r, g, b]. */
function rgb(hex) {
  const h = hex.trim().replace('#', '')
  return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16))
}


const POP = `
.pop-head { display: flex; flex-direction: column; gap: .4rem; }
.pop-head label { display: flex; align-items: center; gap: .5rem; font-weight: 600;
  font-size: .875rem; }
.pop-head select { width: auto; }
.pop-head p { margin: 0; color: var(--site-gray-600); font-size: .8125rem; }
.pop-meta { color: var(--site-gray-500); }
.pop-tiles { display: flex; flex-direction: column; gap: .5rem; margin-top: .9rem; }
.pop-tile-row { display: grid; grid-template-columns: 4.5rem repeat(4, minmax(0, 1fr));
  gap: .5rem; align-items: stretch; font-size: .75rem; }
.pop-tile-row > b { align-self: center; color: var(--site-gray-900); }
.pop-tile { display: flex; flex-direction: column; padding: .4rem .6rem;
  border: 1px solid var(--site-gray-200); border-radius: .5rem; background: var(--arlu-body); }
.pop-tile span { color: var(--site-gray-600); }
.pop-tile strong { color: var(--site-gray-900); font-size: 1.15rem; font-weight: 650; }
.pop-tile em { color: var(--site-gray-500); font-style: normal; }
.pop-main { display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 5fr); gap: 1.25rem;
  align-items: start; margin-top: 1rem; }
@media (width < 760px) { .pop-main { grid-template-columns: minmax(0, 1fr); } }
.pop-stim { max-width: 10rem; }
.pop-raster { position: relative; cursor: pointer; border-radius: .25rem; overflow: hidden;
  background: color-mix(in srgb, var(--site-gray-500) 8%, transparent); }
.pop-raster canvas { display: block; width: 100%; height: 100%; image-rendering: pixelated; }
.pop-head-line { position: absolute; inset-block: 0; width: 1.5px;
  background: var(--site-gray-900); opacity: .7; }
.pop-row { position: absolute; left: 0; width: .5rem; height: 3px; margin-top: -1.5px;
  background: var(--arlu-u); }
.pop-key { display: inline-block; width: .55rem; height: .55rem; border-radius: 2px; }
.pop-cells { margin-top: 1.5rem; }
.pop-cells h3 { margin: 0 0 .5rem; font-size: 1.125rem; font-weight: 650; }
.pop-axes { display: flex; flex-wrap: wrap; align-items: center; gap: .75rem;
  color: var(--site-gray-600); font-size: .8125rem; }
.pop-axes label { display: flex; align-items: center; gap: .35rem; }
.pop-axes select { width: auto; }
.pop-scatters { display: grid; grid-template-columns: repeat(auto-fill, minmax(18rem, 1fr));
  gap: .75rem; margin-top: .6rem; }
`
