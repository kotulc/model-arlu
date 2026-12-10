/**
 * ARLU single-neuron dashboard. Any parameter or protocol change reruns the whole protocol
 * from rest; playback then animates the stored run on a vertical neuron illustration, with
 * state readouts and parameter sliders in tabs beside it.
 */
import { useEffect, useMemo, useReducer, useRef, useState } from 'react'
import { DEFAULTS, SETTINGS, SIDE, THRESHOLD, pattern_at, simulate } from './arlu'
import { Grid, Trace, fmt } from './charts'
import { IconButton, ParamGroup, ProtocolEditor, STIMULI, Timeline, from_pos, to_pos }
  from './controls'
import { LAYOUT, NeuronArt } from './neuron'
import { PRESETS } from './presets'


const N = SIDE * SIDE
// Trace windows: seconds shown around the playhead when not zoomed; 0 shows the whole run
const SPANS = [[30, '30 s'], [60, '60 s'], [300, '5 min'], [0, 'whole run']]

const B_MAX = 1.2  // cap on the bias: above 1 a cell is a pacemaker; higher, deaf to repeats

// Slider specs: [key, [symbol, subscript], description, min, max, scale]
const GROUPS = [
  ['Depression u, target R', [
    ['rho', ['ρ'], 'recovery and relaxation rate', 0.001, 1, 'log'],
    ['c_a', ['c', 'a'], 'depression rate while firing', 0.001, 2, 'log']]],
  ['Learning and firing', [
    ['tau', ['τ'], 'learning time (s)', 0.2, 50, 'log'],
    ['beta', ['β'], 'hysteresis: firing stops below 1 − β', 0.005, 0.5, 'log'],
    ['b', ['b'], 'background bias (above 1: pacemaker)', 0, B_MAX],
    ['lam', ['λ'], 'forgetting of unused synapses (/s)', 1e-5, 1e-1, 'log'],
    ['kappa', ['κ'], 'consolidation of resting weights (/s)', 1e-6, 1e-2, 'log']]],
  ['Initial state (run settings)', [
    ['w0', ['w', '0'], 'initial weight (÷ density)', -1, 1],
    ['spread', ['±'], 'initial spread (uniform w₀ ± s)', 0, 1],
    ['density', ['m'], 'connection density', 0.05, 1]]],
]

// Intrinsic parameters a random cell draws, log-uniform within ×/÷ SPREAD of the defaults; the
// bias is log-uniform in [B_MIN, B_MAX], so about one cell in eleven is a pacemaker
const RANDOM = ['rho', 'c_a', 'tau', 'beta', 'lam', 'kappa'], SPREAD = 2, B_MIN = 1 / 6


/** Draw a random cell: each RANDOM parameter log-uniform around its default, and a bias. */
function random_cell() {
  const cell = RANDOM.map(k => [k, DEFAULTS[k] * SPREAD ** (2 * Math.random() - 1)])
  return { ...Object.fromEntries(cell), b: B_MIN * (B_MAX / B_MIN) ** Math.random() }
}


const INITIAL = { ...DEFAULTS, w0: SETTINGS.w0, spread: SETTINGS.spread,
  density: SETTINGS.density }

// State panels, one per figure row, plotted over [lo, hi]; `also` is a second, faint series and
// `mark` a dotted reference level
const PANELS = [
  { name: 'u', title: 'synaptic resources, bias resource v (faint)', maps: 'u', mean: 'um',
    also: 'v', lo: 0, hi: 1 },
  { name: 'w', title: 'weights', maps: 'w', mean: 'wm', lo: -1, hi: 1 },
  { name: 'c', title: 'credit xᵢuᵢ(R − d)', maps: 'c', mean: 'cm', lo: -2, hi: 2 },
  { name: 'd', title: 'drive, target R (faint), threshold (dotted)', mean: 'd', also: 'R',
    mark: THRESHOLD, lo: -1, hi: 3 },
]


export default function Dashboard() {
  const [params, setParams] = useState(INITIAL)
  const [blocks, setBlocks] = useState(PRESETS[0].blocks)
  const [active, setActive] = useState(PRESETS[0].name)
  const [tab, setTab] = useState('state')
  const [view, setView] = useState(null)  // zoomed [from, to] in seconds, or null for all
  const [span, setSpan] = useState(60)    // trace window in seconds, 0 for the whole run
  const clock = useRef({ t: 0, on: true, speed: 10 })
  const [, redraw] = useReducer(n => n + 1, 0)

  // Rerun the whole protocol whenever parameters or blocks change
  const { run, ms } = useMemo(() => {
    const start = performance.now()
    const { w0, spread, density } = params
    const run = simulate(params, blocks, { w0, spread, density })
    return { run, ms: performance.now() - start }
  }, [params, blocks])
  const latest = useRef(run)
  latest.current = run
  const end = useRef(0)  // playback stops here: the end of the shown interval

  // Playback: advance by wall time × speed, stopping at the end of the run
  useEffect(() => {
    let raf, last = performance.now()
    const tick = now => {
      const c = clock.current, T = end.current || latest.current.T
      if (c.on) {
        // Frame timestamps can precede the effect's start, so clamp elapsed time at 0
        c.t = Math.min(c.t + Math.min(Math.max(now - last, 0), 50) / 1000 * c.speed, T)
        if (c.t >= T) c.on = false
        redraw()
      }
      last = now
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [])

  const c = clock.current
  const sample = run.dt * run.stride
  const time = Math.min(c.t, run.T)
  const i = Math.max(0, Math.min(run.n - 1, Math.floor(time / sample)))

  // Playback interval: the zoomed one, else the whole run
  const [ta, tb] = view && view[1] <= run.T ? view : [0, run.T]
  const first = Math.floor(ta / sample)
  end.current = tb

  // Samples shown by every trace: the zoomed interval, else `span` seconds around the playhead
  const width = span ? Math.min(Math.round(span / sample), run.n) : run.n
  const start = Math.max(0, Math.min(i - Math.floor(width / 2), run.n - width))
  const range = view ? [first, Math.min(Math.max(Math.ceil(tb / sample), first + 2), run.n)]
    : [start, start + width]
  const zoom = ([a, b]) => {
    const tiny = b - a < run.T / 100
    setView(tiny ? null : [a, b])
    if (!tiny && (c.t < a || c.t > b)) c.t = a
    redraw()
  }

  const seek = t => { c.t = t; redraw() }
  const toggle = () => { if (c.t >= tb) c.t = ta; c.on = !c.on; redraw() }
  const edit = fn => { fn(); setActive(null) }
  const load = preset => {
    setParams({ ...INITIAL, ...preset.params })
    setBlocks(preset.blocks)
    setActive(preset.name)
    setView(null)
    Object.assign(c, { t: 0, on: true })
  }

  return (
    <div className="arlu">
      <style dangerouslySetInnerHTML={{ __html: CSS }} />

      <ProtocolEditor blocks={blocks} onChange={b => edit(() => setBlocks(b))} />

      <div className="arlu-transport">
        <Timeline blocks={blocks} T={run.T} time={time} onSeek={seek} view={view}
          onView={zoom} />
        <IconButton icon={c.on ? 'pause' : 'play'} label={c.on ? 'Pause' : 'Play'}
          onClick={toggle} />
        <IconButton icon="restart" label="Restart" onClick={() => seek(ta)} />
        {view && <button className="arlu-unzoom" onClick={() => zoom([0, 0])}>
          Show all</button>}
        <span className="arlu-time">{time.toFixed(1)} / {run.T.toFixed(0)} s</span>
        <span className="arlu-run" suppressHydrationWarning
          title="The whole protocol reruns on every change">
          simulated in {ms.toFixed(0)} ms
        </span>
        <label className="arlu-window">traces
          <select value={span} onChange={e => setSpan(+e.target.value)}>
            {SPANS.map(([v, label]) => <option key={v} value={v}>{label}</option>)}
          </select>
        </label>
        <label className="arlu-speed">speed
          <input type="range" min="0" max="1000" value={to_pos(c.speed, 1, 300, 'log')}
            onChange={e => { c.speed = from_pos(+e.target.value, 1, 300, 'log'); redraw() }} />
          <span>{fmt(c.speed, 2)}×</span>
        </label>
      </div>

      <div className="arlu-main">
        <Figure run={run} i={i} range={range} blocks={blocks}
          onSeek={k => seek(k * sample)} />

        <div className="arlu-side">
          <div className="arlu-tabs" role="tablist">
            {[['state', 'State'], ['params', 'Parameters']].map(([key, label]) => (
              <button key={key} role="tab" aria-selected={tab === key}
                onClick={() => setTab(key)}>{label}</button>
            ))}
          </div>

          {tab === 'state' ? (
            <div role="tabpanel" className="arlu-stack">
              {PANELS.map(p => (
                <Panel key={p.name} {...p} run={run} i={i} range={range} span={view ? 0 : span}
                  onSeek={k => seek(k * sample)} />
              ))}
            </div>
          ) : (
            <div role="tabpanel" className="arlu-stack">
              {GROUPS.map(([title, specs]) => (
                <ParamGroup key={title} title={title} specs={specs} values={params}
                  onChange={(k, v) => edit(() => setParams(p => ({ ...p, [k]: v })))} />
              ))}
              <button onClick={() => load(PRESETS[0])}>Reset to defaults</button>
              <button onClick={() => edit(() => setParams(p => ({ ...p, ...random_cell() })))}>
                Random cell</button>
            </div>
          )}
        </div>
      </div>

      <section className="arlu-cards">
        <article className="arlu-card arlu-wide">
          <h4>Reading the figure</h4>
          <ul>
            <li><b>Top</b>: stimulus <code>x</code>, one synapse per pixel</li>
            <li><b>Dendrites</b>: weights <code>w</code> per synapse, purple when excitatory,
              orange when inhibitory</li>
            <li><b>Soma</b>: target drive <code>R</code>: relaxes toward 1 plus the freshness
              of the input, and is drained by firing</li>
            <li><b>Axon end</b>: firing rate, the share of each sample with <code>y = 1</code>.
              The cell starts firing when the drive <code>d = Σ wᵢuᵢxᵢ + bv</code> reaches 1 and
              stops when it falls below <code>1 − β</code></li>
            <li><b>Bias</b> <code>b</code>: an always-on input with its own resource
              <code>v</code>, depressed by firing like any synapse. Above 1 the cell fires on its
              own, a pacemaker whose period is set by <code>b</code>, <code>β</code>, and
              <code>ρ</code></li>
            <li><b>Synaptic resources</b> <code>u</code> are depressed while the cell fires and
              their input is on, and recover otherwise. Depression ends each firing episode and
              recovery starts the next, so steady input fires in a rhythm; a familiar pattern
              settles, a new one bursts</li>
            <li><b>Credit</b> <code>c</code>: each synapse's learning signal, its effective
              input times the error <code>R − d</code></li>
            <li><b>Weights</b> follow the credit at rate <code>1/τ</code>, shared across active
              inputs, with no bounds. While the cell fires to input, synapses whose input is off
              relax toward their resting weights at rate <code>λ</code> (forgetting); the resting
              weights, the starting weights at first, track the weights at rate <code>κ</code>
              (consolidation)</li>
            <li><b>Timeline</b>: protocol blocks; each bar is one stimulus presentation</li>
            <li><b>State</b>: per-synapse maps at the playhead and means over the run;
              signed maps are purple or green when positive, orange when negative</li>
            <li>Click any trace or the timeline to jump to that time</li>
          </ul>
        </article>
        <h3 className="arlu-wide">Experiments</h3>
        {PRESETS.map(p => (
          <article key={p.name} className="arlu-card" data-active={active === p.name}>
            <h4>{p.name}</h4>
            <p>{p.about}</p>
            <p className="arlu-result">{p.result}</p>
            <button onClick={() => load(p)}>{active === p.name ? 'Loaded' : 'Load'}</button>
          </article>
        ))}
      </section>
    </div>
  )
}


/** The neuron illustration with live overlays: input, weights, and R and y over `range`. */
function Figure({ run, i, range, blocks, onSeek }) {
  const { input, weights, soma, R, out } = LAYOUT
  const at = i * N, dt = run.dt * run.stride, weights_now = run.w.subarray(at, at + N)
  const [a, b] = range, shown = { from: a, to: b, i, dt, onSeek }

  return (
    <svg viewBox={`0 0 ${LAYOUT.width} ${LAYOUT.height}`} className="arlu-figure" role="img"
      aria-label={`Neuron at ${(i * dt).toFixed(1)} s: resources ${fmt(run.R[i])}, `
        + `activation ${fmt(run.y[i])}`}>
      <NeuronArt />

      {/* Weights laid over the dendritic arbor they belong to */}
      <Grid x={weights.x} y={weights.y} size={weights.size} side={SIDE} base={false}
        values={weights_now} color="var(--arlu-w)" neg="var(--arlu-zneg)" />
      <rect x={weights.x - 3} y={weights.y - 3} width={weights.size + 6}
        height={weights.size + 6} rx="5" className="arlu-frame" />
      <text x={soma.cx} y={weights.y - 10} textAnchor="middle" className="arlu-label arlu-halo">
        w · weights <tspan className="arlu-value">{summary(weights_now, run.m)}</tspan>
      </text>

      {/* Input: the stimulus screen above the dendrites */}
      <g className="arlu-screen">
        <rect x={input.x - 4} y={input.y - 4} width={input.size + 8} height={input.size + 8}
          rx="6" />
        <Grid x={input.x} y={input.y} size={input.size} side={SIDE}
          values={run.x.subarray(at, at + N)} color="#fff" gap={1.5} />
      </g>
      <text x={soma.cx} y={input.y - 10} textAnchor="middle" className="arlu-label">
        x · <tspan className="arlu-value">{stimulus_label(blocks, i * dt)}</tspan>
      </text>

      {/* Soma: available resources, overlaid on the cell body */}
      <Readout box={R} data={run.R} color="var(--arlu-R)" {...shown} max={3}
        label="R · target drive" />

      {/* Output: activation at the axon terminals */}
      <Readout box={out} data={run.yr} color="var(--arlu-y)" {...shown} label="y · firing rate" />
      <text x={out.x - 6} y={out.y + out.h + 22} className="arlu-axis">{fmt(a * dt)} s</text>
      <text x={out.x + out.w + 6} y={out.y + out.h + 22} textAnchor="end" className="arlu-axis">
        {fmt(Math.min(b, run.n) * dt)} s
      </text>
      <text x={out.x + out.w / 2} y={out.y + out.h + 22} textAnchor="middle" className="arlu-axis">
        drive d {fmt(run.d[i])} · target R {fmt(run.R[i])} · threshold 1
      </text>
    </svg>
  )
}


/** A framed trace of samples [from, to) on [0, max] in its series color, labeled with the
 * playhead value. */
function Readout({ box, data, color, from, to, i, dt, onSeek, label, max = 1 }) {
  const { x, y, w, h } = box
  const shown = data.subarray(from, to), inside = i >= from && i < to
  return (
    <g>
      <rect x={x - 6} y={y - 6} width={w + 12} height={h + 12} rx="6" className="arlu-plot"
        style={{ stroke: color }} />
      <Trace x={x} y={y} w={w} h={h} data={shown} color={color} max={max}
        cursor={inside ? i - from : undefined} dt={dt} t0={from * dt}
        onSeek={k => onSeek(k + from)} area />
      <text x={x - 6} y={y - 14} className="arlu-label arlu-halo">
        {label} <tspan className="arlu-value">{fmt(data[i])}</tspan>
      </text>
    </g>
  )
}


/**
 * One state variable: its map at the playhead (if any) in a fixed left column, beside its trace
 * over samples `range` (the zoomed interval or a window around the playhead).
 */
function Panel({ name, title, maps, mean: key, also, mark, lo, hi, run, i, range, span,
    onSeek }) {
  const color = `var(--arlu-${name})`, dt = run.dt * run.stride, top = Math.max(-lo, hi)
  const [from, to] = range
  const data = run[key].subarray(from, to)
  const W = 340, map = 76, left = map + 12, inside = i >= from && i < to
  const plot = { x: left, y: 2, w: W - left, h: map - 4, min: lo, max: hi, dt, t0: from * dt,
    onSeek: k => onSeek(k + from) }

  return (
    <figure className="arlu-panel">
      <figcaption>
        <span className="arlu-swatch" style={{ background: color }} />
        <b>{name}</b> {title}
        <span className="arlu-now">{fmt(run[key][i])}
          {also && ` · ${also} ${fmt(run[also][i])}`}</span>
      </figcaption>
      <svg viewBox={`0 0 ${W} ${map}`}>
        {/* The map at the playhead, or one block holding the playhead value */}
        <Grid x={0} y={0} size={map} side={maps ? SIDE : 1} gap={maps ? 1.5 : 4} color={color}
          neg={lo < 0 ? 'var(--arlu-zneg)' : undefined} max={top}
          values={maps ? run[maps].subarray(i * N, (i + 1) * N) : [run[key][i]]} />
        {mark !== undefined && (y => <line x1={left} x2={W} y1={y} y2={y} className="arlu-mark" />)(
          2 + (map - 4) * (hi - mark) / (hi - lo))}
        {also && <Trace {...plot} data={run[also].subarray(from, to)} color={`var(--arlu-${also})`}
          faint />}
        <Trace {...plot} data={data} color={color} cursor={inside ? i - from : undefined} />
      </svg>
      <p>
        {maps && <b>{summary(run[maps].subarray(i * N, (i + 1) * N), run.m)} · </b>}
        {`range [${lo}, ${hi}]`}{maps ? (lo < 0 ? ' · map: + / orange −' : ' · map') : ' · block: now'}
        {span ? ` · ${span} s around the playhead` : ''}
      </p>
    </figure>
  )
}


/** Mean, range, and share below zero of connected synapses, e.g. "0.12 [−0.4, 0.9] 30% < 0". */
function summary(values, m) {
  let n = 0, sum = 0, lo = Infinity, hi = -Infinity, neg = 0
  values.forEach((v, j) => {
    if (!m[j]) return
    n++; sum += v; lo = Math.min(lo, v); hi = Math.max(hi, v); neg += v < 0
  })
  if (!n) return '—'
  return `${fmt(sum / n, 2)} [${fmt(lo, 2)}, ${fmt(hi, 2)}] ${Math.round(100 * neg / n)}% < 0`
}


/** Stimulus shown at time t, e.g. "Flash (whole field)" or "Cycle: loom". */
function stimulus_label(blocks, t) {
  let start = 0
  for (const b of blocks) {
    if (t < start + b.length || b === blocks.at(-1)) {
      if (b.pattern !== 'cycle') return STIMULI[b.pattern]
      return `Cycle: ${pattern_at('cycle', t - start, b.period, b.onset)}`
    }
    start += b.length
  }
  return ''
}


// Shared with the population replay page
export const CSS = `
.arlu {
  --arlu-y: #257de0; --arlu-u: #f2a600; --arlu-R: #00b894;
  --arlu-c: #008a17; --arlu-zneg: #f47230; --arlu-w: #6a4ce2; --arlu-d: #ee7fac;
  --arlu-v: var(--site-gray-900);
  --arlu-loom: #0088a3; --arlu-bar: #a86d0c; --arlu-dot: #c43d6b; --arlu-noise: #7360d6;
  --arlu-ink: var(--site-gray-500);
  --arlu-body: color-mix(in srgb, var(--site-gray-900) 5%, var(--site-chrome-bg));
  margin-top: 1.25rem; font-variant-numeric: tabular-nums;
}
.dark .arlu {
  --arlu-y: #338ced; --arlu-u: #d28e05; --arlu-R: #00a888;
  --arlu-c: #0aac23; --arlu-zneg: #e76624; --arlu-w: #9887ef; --arlu-d: #e24d8b;
  --arlu-loom: #1d9aa6; --arlu-bar: #c08420; --arlu-dot: #d9507e; --arlu-noise: #8f7ae8;
}
.arlu button {
  padding: .3rem .65rem; border: 1px solid var(--site-gray-200); border-radius: .35rem;
  color: var(--site-gray-900); font-size: .8125rem;
}
.arlu button:hover { background: var(--site-gray-100); }
.arlu .arlu-icon { display: inline-grid; place-items: center; width: 2rem; height: 2rem;
  padding: 0; }
.arlu-icon svg { width: 1rem; height: 1rem; }
.arlu input[type="range"] { accent-color: var(--site-primary-600); min-width: 0; }
.arlu :is(select, input[type="number"]) {
  width: 100%; padding: .2rem .35rem; border: 1px solid var(--site-gray-200);
  border-radius: .3rem; background: transparent; color: var(--site-gray-900); font: inherit;
}
.arlu select option { background: var(--site-chrome-bg); }
.arlu-group {
  margin: 0; padding: .5rem .75rem .65rem; border: 1px solid var(--site-gray-200);
  border-radius: .5rem;
}
.arlu-group legend { padding-inline: .25rem; color: var(--site-gray-900);
  font-size: .8125rem; font-weight: 600; }
.arlu-slider {
  display: grid; grid-template-columns: 8.5rem minmax(0, 1fr) 3.2rem; align-items: center;
  column-gap: .5rem; margin-top: .3rem; font-size: .75rem; color: var(--site-gray-600);
}
.arlu-slider span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.arlu-slider b, .arlu-slider output { color: var(--site-gray-900); }
.arlu-slider output { text-align: end; }
.arlu-protocol { font-size: .8125rem; overflow-x: auto; }
.arlu-protocol table { width: 100%; margin: 0; border-collapse: collapse; display: table; }
.arlu-protocol :is(th, td) { padding: .2rem .3rem; border: 0; background: none; }
.arlu-protocol th { color: var(--site-gray-500); font-weight: 500; text-align: start; }
.arlu-protocol tr { border: 0; background: none !important; }
.arlu-protocol td:first-child { min-width: 11rem; }
.arlu-protocol-foot { display: flex; align-items: center; gap: .6rem; margin-top: .35rem;
  color: var(--site-gray-500); font-size: .75rem; }
.arlu-transport {
  position: sticky; top: var(--nextra-navbar-height, 4rem); z-index: 5;
  display: flex; flex-wrap: wrap; align-items: center; gap: .5rem;
  margin-top: 1.25rem; padding: .5rem 0; border-block: 1px solid var(--site-gray-200);
  background: var(--site-chrome-bg);
}
.arlu-time { min-width: 7rem; color: var(--site-gray-600); font-size: .8125rem; }
.arlu-run { color: var(--site-gray-500); font-size: .75rem; }
.arlu-speed { display: flex; align-items: center; gap: .4rem; margin-inline-start: auto;
  color: var(--site-gray-600); font-size: .8125rem; }
.arlu-speed input { width: 7rem; }
.arlu-mark { stroke: var(--site-gray-500); stroke-width: 1.25; stroke-dasharray: 1.5 3;
  stroke-linecap: round; }
.arlu-window { display: flex; align-items: center; gap: .4rem; font-size: .8125rem;
  color: var(--site-gray-600); }
.arlu-speed span { min-width: 2.5rem; }
.arlu-timeline { position: relative; flex-basis: 100%; margin: 0 .4rem; cursor: pointer;
  touch-action: none; outline-offset: 4px; user-select: none; }
.arlu-tl-labels { position: relative; height: 1.15rem; }
.arlu-tl-labels span { position: absolute; top: 0; display: flex; align-items: center;
  gap: .55rem; padding-inline-start: .15rem; overflow: hidden; color: var(--site-gray-700);
  font-size: .6875rem; font-weight: 600; white-space: nowrap; }
.arlu-tl-labels em { display: inline-flex; align-items: center; gap: .2rem; font-style: normal;
  font-weight: 400; color: var(--site-gray-500); }
.arlu-tl-labels em i { width: .5rem; height: .5rem; border-radius: 1px; }
.arlu-tl-lane { position: relative; height: 1.9rem; overflow: hidden;
  border: 1px solid var(--site-gray-300); border-radius: .35rem; background: var(--arlu-body); }
.arlu-tl-block { position: absolute; inset-block: 0; border-inline-start: 1px solid
  var(--site-gray-300); background: color-mix(in srgb, var(--site-gray-500) 10%, transparent); }
.arlu-tl-block:first-child { border-inline-start: 0; }
.arlu-tl-block[data-off] { background: repeating-linear-gradient(135deg, transparent 0 5px,
  color-mix(in srgb, var(--site-gray-500) 14%, transparent) 5px 6px); }
.arlu-tl-marks i { position: absolute; inset-block: .3rem; min-width: 2px;
  border-radius: 1px; }
.arlu-timeline i[data-p] { background: var(--site-gray-900); }
.arlu-timeline i[data-p="loom"] { background: var(--arlu-loom); }
.arlu-timeline i[data-p="bar"] { background: var(--arlu-bar); }
.arlu-timeline i[data-p="dot"] { background: var(--arlu-dot); }
.arlu-timeline i[data-p="noise"] { background: var(--arlu-noise); }
.arlu-tl-fill { position: absolute; inset-block: 0; left: 0; pointer-events: none;
  background: color-mix(in srgb, var(--site-primary-600) 16%, transparent); }
.arlu-tl-view { position: absolute; inset-block: 0; pointer-events: none;
  outline: 2px solid var(--site-primary-600); outline-offset: -2px; border-radius: 2px;
  background: color-mix(in srgb, var(--site-primary-600) 10%, transparent); }
.arlu-unzoom { font-size: .75rem; padding: .15rem .5rem; border-radius: .25rem; cursor: pointer;
  border: 1px solid var(--site-gray-400); background: none; color: inherit; }
.arlu-tl-ruler { position: relative; height: 1.25rem; cursor: col-resize;
  color: var(--site-gray-500); font-size: .6875rem; font-variant-numeric: tabular-nums; }
.arlu-tl-ruler span { position: absolute; top: 0; padding-top: .3rem; white-space: nowrap;
  transform: translateX(-50%); }
.arlu-tl-ruler span::before { content: ''; position: absolute; top: 0; left: 50%; width: 1px;
  height: .25rem; background: var(--site-gray-400); }
.arlu-tl-ruler span:first-child { transform: none; }
.arlu-tl-ruler span:first-child::before { left: 0; }
.arlu-tl-ruler span:last-child:not(:first-child) { transform: translateX(-100%); }
.arlu-tl-ruler span:last-child:not(:first-child)::before { left: auto; right: 0; }
.arlu-tl-head { position: absolute; top: .9rem; bottom: 1.1rem; width: 2px; margin-left: -1px;
  border-radius: 1px; background: var(--site-primary-600); pointer-events: none; }
.arlu-tl-head::before { content: ''; position: absolute; top: 0; left: 50%; width: 10px;
  height: 10px; border-radius: 50%; background: var(--site-primary-600);
  transform: translate(-50%, -30%); }
.arlu-main {
  display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 6fr); gap: 1.25rem;
  align-items: start; margin-top: 1rem;
}
@media (width < 760px) { .arlu-main { grid-template-columns: minmax(0, 1fr); } }
.arlu-figure { display: block; width: 100%; height: auto; }
.arlu-figure text { font-family: inherit; }
.arlu-art-outline path { fill: var(--arlu-ink); stroke: var(--arlu-ink); stroke-width: 3.2;
  stroke-linejoin: round; }
.arlu-art-fill path { fill: var(--arlu-body); }
.arlu-art-detail path { fill: none; stroke: var(--arlu-ink); stroke-width: 1.4;
  stroke-linecap: round; }
.arlu-art-weave path { fill: none; stroke: var(--arlu-ink); stroke-width: 1; opacity: .6; }
.arlu-screen > rect { fill: #050505; stroke: var(--arlu-ink); stroke-width: 1.5; }
.arlu-screen .arlu-cell { fill: #171717; }
.arlu-cell { fill: var(--site-gray-100); }
.arlu-plot { fill: color-mix(in srgb, var(--arlu-body) 72%, transparent); stroke-width: 1.5; }
.arlu-frame { fill: none; stroke: var(--arlu-ink); stroke-width: 1.25; stroke-dasharray: 4 3; }
.arlu-sub { font-size: 10px; }
.arlu-tabs { display: flex; gap: .25rem; margin-bottom: .6rem;
  border-bottom: 1px solid var(--site-gray-200); }
.arlu .arlu-tabs button { margin-bottom: -1px; border: 0; border-bottom: 2px solid transparent;
  border-radius: 0; color: var(--site-gray-500); font-weight: 600; }
.arlu .arlu-tabs button[aria-selected="true"] { border-bottom-color: var(--site-primary-600);
  color: var(--site-gray-900); }
.arlu-stack { display: flex; flex-direction: column; gap: .6rem; }
.arlu-stack > button { align-self: flex-start; }
.arlu-panel { margin: 0; padding: .5rem .65rem; border: 1px solid var(--site-gray-200);
  border-radius: .5rem; background: var(--arlu-body); }
.arlu-panel figcaption { display: flex; align-items: center; gap: .4rem; margin-bottom: .4rem;
  color: var(--site-gray-600); font-size: .8125rem; white-space: nowrap; overflow: hidden; }
.arlu-panel b { color: var(--site-gray-900); }
.arlu-now { margin-inline-start: auto; flex-shrink: 0; color: var(--site-gray-900);
  font-weight: 600; font-variant-numeric: tabular-nums; }
.arlu-swatch { width: .6rem; height: .6rem; border-radius: 2px; }
.arlu-panel svg { display: block; width: 100%; height: auto; }
.arlu-panel p { margin: .3rem 0 0; color: var(--site-gray-500); font-size: .7rem;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  font-variant-numeric: tabular-nums; }
.arlu-label { fill: var(--site-gray-600); font-size: 14px; }
.arlu-value { fill: var(--site-gray-900); font-weight: 600; font-variant-numeric: tabular-nums; }
.arlu-halo { paint-order: stroke; stroke: var(--arlu-body); stroke-width: 4px;
  stroke-linejoin: round; }
.arlu-axis { fill: var(--site-gray-500); font-size: 12px; }
.arlu-baseline { stroke: var(--site-gray-400); stroke-width: 1; }
.arlu-playhead { stroke: var(--site-gray-900); stroke-width: 1.25; opacity: .7; }
.arlu-crosshair { stroke: var(--site-gray-500); stroke-width: 1; stroke-dasharray: 3 3; }
.arlu-ring { stroke: var(--site-chrome-bg); stroke-width: 2; }
.arlu-tip { fill: var(--site-gray-900); font-size: 12px; font-weight: 600;
  paint-order: stroke; stroke: var(--arlu-body); stroke-width: 4px; }
.arlu-cards {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(14rem, 1fr));
  gap: .75rem; margin-top: 1.5rem;
}
.arlu-card {
  display: flex; flex-direction: column; gap: .4rem; padding: .75rem .85rem;
  border: 1px solid var(--site-gray-200); border-radius: .5rem; font-size: .8125rem;
  color: var(--site-gray-600);
}
.arlu-card[data-active="true"] { border-color: var(--site-primary-600);
  background: var(--site-primary-100); }
.arlu-card h4 { margin: 0; color: var(--site-gray-900); font-size: .9rem; font-weight: 650; }
.arlu-card p, .arlu-card ul { margin: 0; }
.arlu-card ul { padding-inline-start: 1rem; list-style: disc; }
.arlu-card .arlu-result { flex: 1; color: var(--site-gray-900); }
.arlu-wide { grid-column: 1 / -1; }
.arlu-card.arlu-wide ul { columns: 2 18rem; column-gap: 2rem; }
.arlu-cards > h3 { margin: .75rem 0 0; font-size: 1.125rem; font-weight: 650; }
.arlu-card button { align-self: flex-start; }
`
