/** What every dashboard shares: playback, the transport bar, trace panels, and cards. */
import { useEffect, useReducer, useRef, useState } from 'react'
import { Grid, Trace, fmt } from './charts'
import { IconButton, Timeline, from_pos, to_pos } from './controls'


/**
 * Playback of a run of n samples, `sample` time units apart. Returns the playhead (`time`, sample
 * `i`), the samples to show (`range`: the zoomed interval, else `span` units around the playhead),
 * and what moves them.
 */
export function usePlayer(n, sample, start_span, speed) {
  const [view, setView] = useState(null)  // zoomed [from, to] in time, or null for all
  const [span, setSpan] = useState(start_span)  // trace window in time, 0 for the whole run
  const clock = useRef({ t: 0, on: true, speed })
  const end = useRef(0)  // playback stops here: the end of the shown interval
  const [, redraw] = useReducer(k => k + 1, 0)

  // Advance by wall time × speed, stopping at the end of the interval
  useEffect(() => {
    let raf, last = performance.now()
    const tick = now => {
      const c = clock.current
      if (c.on && end.current) {
        // Frame timestamps can precede the effect's start, so clamp elapsed time at 0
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

  const c = clock.current, T = n * sample, time = Math.min(c.t, T)
  const i = Math.max(0, Math.min(n - 1, Math.floor(time / sample)))
  const zoomed = view && view[1] <= T ? view : null, [ta, tb] = zoomed ?? [0, T]
  end.current = tb

  const width = span ? Math.min(Math.round(span / sample), n) : n, first = Math.floor(ta / sample)
  const from = Math.max(0, Math.min(i - Math.floor(width / 2), n - width))
  const range = zoomed ? [first, Math.min(Math.max(Math.ceil(tb / sample), first + 2), n)]
    : [from, from + width]

  return { time, T, i, n, sample, range, view: zoomed, span, setSpan, on: c.on, speed: c.speed,
    seek: t => { c.t = t; redraw() },
    toggle: () => { if (c.t >= tb) c.t = ta; c.on = !c.on; redraw() },
    restart: () => { c.t = ta; redraw() },
    rewind: () => { setView(null); Object.assign(c, { t: 0, on: true }) },
    set_speed: v => { c.speed = v; redraw() },
    zoom: ([a, b]) => {
      const tiny = b - a < T / 100
      setView(tiny ? null : [a, b])
      if (!tiny && (c.t < a || c.t > b)) c.t = a
      redraw()
    } }
}


/** Timeline, play, restart, trace window, and speed, in one bar that stays in view. */
export function Transport({ player: p, bands, spans, speeds: [slow, fast], unit, note }) {
  return (
    <div className="arlu-transport">
      <Timeline bands={bands} T={p.T} time={p.time} onSeek={p.seek} view={p.view} onView={p.zoom}
        unit={unit} />
      <IconButton icon={p.on ? 'pause' : 'play'} label={p.on ? 'Pause' : 'Play'}
        onClick={p.toggle} />
      <IconButton icon="restart" label="Restart" onClick={p.restart} />
      {p.view && <button className="arlu-unzoom" onClick={() => p.zoom([0, 0])}>Show all</button>}
      <span className="arlu-time">
        {p.time.toFixed(unit === 's' ? 1 : 0)} / {p.T.toFixed(0)} {unit}</span>
      <span className="arlu-run" suppressHydrationWarning>{note}</span>
      <label className="arlu-window">traces
        <select value={p.span} onChange={e => p.setSpan(+e.target.value)}>
          {spans.map(([v, label]) => <option key={v} value={v}>{label}</option>)}
        </select>
      </label>
      <label className="arlu-speed">speed
        <input type="range" min="0" max="1000" value={to_pos(p.speed, slow, fast, 'log')}
          onChange={e => p.set_speed(from_pos(+e.target.value, slow, fast, 'log'))} />
        <span>{fmt(p.speed, 2)}{unit === 's' ? '×' : '/s'}</span>
      </label>
    </div>
  )
}


/** Tabs over one panel; `tabs` maps each label to its content. */
export function Tabs({ tabs }) {
  const [tab, setTab] = useState(Object.keys(tabs)[0])
  return (
    <div className="arlu-side">
      <div className="arlu-tabs" role="tablist">
        {Object.keys(tabs).map(key => (
          <button key={key} role="tab" aria-selected={tab === key}
            onClick={() => setTab(key)}>{key}</button>
        ))}
      </div>
      <div role="tabpanel" className="arlu-stack">{tabs[tab]}</div>
    </div>
  )
}


/** A framed trace in the figure over the shown samples, labeled with the playhead value;
 * `also` is a second, faint series [data, color]. */
export function Readout({ box: { x, y, w, h }, data, color, player: p, label, min = 0, max = 1,
    also, unit, area = true }) {
  const [from, to] = p.range, dt = p.sample
  const plot = { x, y, w, h, min, max, dt, t0: from * dt, unit,
    onSeek: k => p.seek((k + from) * dt) }
  return (
    <g>
      <rect x={x - 6} y={y - 6} width={w + 12} height={h + 12} rx="6" className="arlu-plot"
        style={{ stroke: color }} />
      {also && <Trace {...plot} data={also[0].subarray(from, to)} color={also[1]} faint />}
      <Trace {...plot} data={data.subarray(from, to)} color={color} cursor={p.i - from}
        area={area} />
      <text x={x - 6} y={y - 14} className="arlu-label arlu-halo">
        {label} <tspan className="arlu-value">{fmt(data[p.i])}</tspan>
      </text>
    </g>
  )
}


/**
 * One state variable: its map at the playhead (`values`, `side` wide; else one block holding the
 * value) in a fixed left column, beside its trace over the shown samples. `also` is a second, faint
 * series [data, color, name]; `mark` a dotted reference level.
 */
export function Panel({ name, title, color, values, side = 1, data, also, mark, lo = 0, hi = 1,
    top = Math.max(-lo, hi), player: p, note, unit }) {
  const [from, to] = p.range, dt = p.sample, W = 340, map = 76, left = map + 12
  const plot = { x: left, y: 2, w: W - left, h: map - 4, min: lo, max: hi, dt, t0: from * dt, unit,
    onSeek: k => p.seek((k + from) * dt) }
  const y = 2 + (map - 4) * (hi - mark) / (hi - lo)
  return (
    <figure className="arlu-panel">
      <figcaption>
        <span className="arlu-swatch" style={{ background: color }} />
        <b>{name}</b> {title}
        <span className="arlu-now">{fmt(data[p.i])}
          {also && ` · ${also[2]} ${fmt(also[0][p.i])}`}</span>
      </figcaption>
      <svg viewBox={`0 0 ${W} ${map}`}>
        <Grid x={0} y={0} size={map} side={side} gap={side > 1 ? Math.min(1.5, 12 / side) : 4}
          color={color} neg="var(--arlu-zneg)" max={top} values={values ?? [data[p.i]]} />
        {mark !== undefined && <line x1={left} x2={W} y1={y} y2={y} className="arlu-mark" />}
        {also && <Trace {...plot} data={also[0].subarray(from, to)} color={also[1]} faint />}
        <Trace {...plot} data={data.subarray(from, to)} color={color} cursor={p.i - from} />
      </svg>
      <p>{note ? `${note} · ` : ''}range [{fmt(lo)}, {fmt(hi)}]
        {values ? (lo < 0 || !note ? ' · map at the playhead' : ' · map') : ' · block: now'}</p>
    </figure>
  )
}


/** The reading guide and one card per experiment. */
export function Cards({ guide, presets, active, onLoad }) {
  return (
    <section className="arlu-cards">
      <article className="arlu-card arlu-wide">
        <h4>Reading the figure</h4>
        <ul>{guide.map(([term, text]) => <li key={term}><b>{term}</b>: {text}</li>)}</ul>
      </article>
      <h3 className="arlu-wide">Experiments</h3>
      {presets.map(p => (
        <article key={p.name} className="arlu-card" data-active={active === p.name}>
          <h4>{p.name}</h4>
          <p>{p.about}</p>
          <p className="arlu-result">{p.result}</p>
          <button onClick={() => onLoad(p)}>{active === p.name ? 'Loaded' : 'Load'}</button>
        </article>
      ))}
    </section>
  )
}


/** Mean, range, and share below zero of values where `m` is set (all if absent). */
export function summary(values, m) {
  const a = Array.from(values).filter((_, j) => !m || m[j])
  if (!a.length) return '—'
  const share = Math.round(100 * a.filter(v => v < 0).length / a.length)
  return `${fmt(a.reduce((s, v) => s + v, 0) / a.length, 2)} [${fmt(Math.min(...a), 2)}, `
    + `${fmt(Math.max(...a), 2)}] ${share}% < 0`
}


/** Result of a slow `compute` and its time in ms, rerun shortly after `deps` stop changing. `run` is
 * null until the first result, which is computed in the browser, not while the page is built. */
export function useRun(compute, deps) {
  const [state, setState] = useState({ run: null, ms: 0 })
  useEffect(() => {
    const wait = setTimeout(() => {
      const start = performance.now(), run = compute()
      setState({ run, ms: performance.now() - start })
    }, state.run ? 200 : 0)
    return () => clearTimeout(wait)
  }, deps)
  return state
}
