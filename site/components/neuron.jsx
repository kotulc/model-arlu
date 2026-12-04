/**
 * Textbook-style neuron illustration, oriented vertically: dendrites rise under the weights
 * grid, the soma sits mid-figure, and a myelinated axon descends to terminals above the output.
 * Geometry is generated once from fixed seeds, so every render is identical.
 */
import { memo } from 'react'


// Figure layout shared with the data overlays (viewBox units)
export const LAYOUT = {
  width: 400, height: 792,
  input: { x: 135, y: 24, size: 130 },
  weights: { x: 135, y: 182, size: 130 },
  soma: { cx: 200, cy: 398, rx: 80, ry: 52 },
  R: { x: 146, y: 382, w: 108, h: 38 },
  axon: { x: 200, top: 446, bottom: 652 },
  out: { x: 40, y: 704, w: 320, h: 60 },
}

// Dendrite tips spread under and around the weights grid, so the grid overlays the arbor
const APICAL_TIPS = [[60, 206], [74, 258], [98, 300], [130, 306], [156, 284], [180, 302],
  [200, 250], [220, 302], [244, 284], [270, 306], [302, 300], [326, 258], [340, 206]]
const BASAL = [
  { root: [142, 432], tips: [[80, 446], [86, 484], [116, 508]] },
  { root: [258, 432], tips: [[320, 446], [314, 484], [284, 508]] },
]
const TERMINAL_TIPS = [[126, 680], [156, 688], [186, 692], [214, 692], [244, 688], [274, 680]]
const SHEATHS = 3, NODE_GAP = 9, SHEATH_W = 26


/** Build every outline shape and detail stroke once. */
function build() {
  const rand = seeded(7), shapes = [], details = []
  const { soma, axon } = LAYOUT

  // Dendrites: apical tree to the grid, two basal tufts below the soma
  tree([soma.cx, soma.cy - soma.ry + 6], APICAL_TIPS, shapes, details, rand, 2.2)
  for (const b of BASAL) tree(b.root, b.tips, shapes, details, rand, 1.6)

  // Soma and axon hillock tapering into the axon core
  shapes.push(ellipse(soma.cx, soma.cy, soma.rx, soma.ry))
  shapes.push(tube([axon.x, axon.top - 14], [axon.x, axon.top + 8], [axon.x, axon.top + 32],
    40, 9))
  shapes.push(tube([axon.x, axon.top], [axon.x, (axon.top + axon.bottom) / 2], [axon.x,
    axon.bottom], 8, 7))

  // Myelin sheaths separated by nodes of Ranvier
  const top = axon.top + 36, span = axon.bottom - 6 - top
  const len = (span - (SHEATHS - 1) * NODE_GAP) / SHEATHS
  const sheaths = []
  for (let i = 0; i < SHEATHS; i++) {
    const y = top + i * (len + NODE_GAP)
    sheaths.push({ x: axon.x - SHEATH_W / 2, y, w: SHEATH_W, h: len })
    shapes.push(rounded(axon.x - SHEATH_W / 2, y, SHEATH_W, len, 10))
  }

  // Axon terminals ending in boutons
  tree([axon.x, axon.bottom], TERMINAL_TIPS, shapes, details, rand, 1.1, false)
  for (const [x, y] of TERMINAL_TIPS) shapes.push(ellipse(x, y + 2, 6, 5))

  return { shapes, details, sheaths }
}


/** Recursive branching from root to tips: split tips left/right, bifurcate toward each half. */
function tree(root, tips, shapes, details, rand, scale, spines = true) {
  const width = n => scale * (1.4 + 1.5 * Math.sqrt(n))

  if (tips.length === 1) {
    const tip = tips[0]
    shapes.push(tube(root, bend(root, tip, rand), tip, width(1), 1.4))
    if (spines) details.push(...spine_marks(root, tip, rand))
    return
  }

  // Branch point partway toward the centroid of this subtree's tips
  const sorted = [...tips].sort((a, b) => a[0] - b[0])
  const cx = sorted.reduce((s, t) => s + t[0], 0) / tips.length
  const cy = sorted.reduce((s, t) => s + t[1], 0) / tips.length
  const f = 0.34 + 0.14 * rand()
  const node = [root[0] + (cx - root[0]) * f + (rand() - 0.5) * 8, root[1] + (cy - root[1]) * f]
  const w = width(tips.length)

  shapes.push(tube(root, bend(root, node, rand), node, w, w * 0.88))
  shapes.push(ellipse(node[0], node[1], w * 0.46, w * 0.46))

  const half = Math.ceil(sorted.length / 2)
  tree(node, sorted.slice(0, half), shapes, details, rand, scale, spines)
  tree(node, sorted.slice(half), shapes, details, rand, scale, spines)
}


/** Short paired strokes along a terminal branch, drawn as dendritic spines. */
function spine_marks(a, b, rand) {
  const dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy)
  const nx = -dy / len, ny = dx / len, marks = []

  for (let t = 0.35; t < 0.95; t += 0.12 + rand() * 0.08) {
    const side = rand() < 0.5 ? -1 : 1, x = a[0] + dx * t, y = a[1] + dy * t
    marks.push(`M ${f1(x + nx * side * 2)} ${f1(y + ny * side * 2)} `
      + `l ${f1(nx * side * 4)} ${f1(ny * side * 4)}`)
  }
  return marks
}


/** Control point bowing a segment sideways for a hand-drawn look. */
function bend(a, b, rand) {
  const dx = b[0] - a[0], dy = b[1] - a[1], k = (rand() - 0.5) * 0.3
  return [(a[0] + b[0]) / 2 - dy * k, (a[1] + b[1]) / 2 + dx * k]
}


/** Closed outline of a quadratic curve swept with width tapering from w0 to w1. */
function tube(p0, c, p1, w0, w1, n = 14) {
  const left = [], right = []

  for (let i = 0; i <= n; i++) {
    const t = i / n, m = 1 - t
    const x = m * m * p0[0] + 2 * m * t * c[0] + t * t * p1[0]
    const y = m * m * p0[1] + 2 * m * t * c[1] + t * t * p1[1]
    const dx = 2 * m * (c[0] - p0[0]) + 2 * t * (p1[0] - c[0])
    const dy = 2 * m * (c[1] - p0[1]) + 2 * t * (p1[1] - c[1])
    const len = Math.hypot(dx, dy) || 1, r = (w0 + (w1 - w0) * t) / 2
    left.push([x - dy / len * r, y + dx / len * r])
    right.push([x + dy / len * r, y - dx / len * r])
  }
  const pts = [...left, ...right.reverse()]
  return 'M ' + pts.map(([x, y]) => `${f1(x)} ${f1(y)}`).join(' L ') + ' Z'
}


function ellipse(cx, cy, rx, ry) {
  return `M ${f1(cx - rx)} ${f1(cy)} a ${f1(rx)} ${f1(ry)} 0 1 0 ${f1(2 * rx)} 0 `
    + `a ${f1(rx)} ${f1(ry)} 0 1 0 ${f1(-2 * rx)} 0 Z`
}


function rounded(x, y, w, h, r) {
  return `M ${x + r} ${y} H ${x + w - r} A ${r} ${r} 0 0 1 ${x + w} ${y + r} V ${y + h - r} `
    + `A ${r} ${r} 0 0 1 ${x + w - r} ${y + h} H ${x + r} A ${r} ${r} 0 0 1 ${x} ${y + h - r} `
    + `V ${y + r} A ${r} ${r} 0 0 1 ${x + r} ${y} Z`
}


/** Deterministic uniform random source (mulberry32). */
function seeded(seed) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6D2B79F5) >>> 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}


function f1(v) { return v.toFixed(1) }


const ART = build()


/**
 * Draw the neuron. Every shape is drawn twice, a thick outline pass then a fill pass, so
 * overlapping branches merge into one continuous outline like a pen illustration.
 */
export const NeuronArt = memo(function NeuronArt() {
  const { shapes, details, sheaths } = ART
  return (
    <g className="arlu-art">
      <g className="arlu-art-outline">{shapes.map((d, i) => <path key={i} d={d} />)}</g>
      <g className="arlu-art-fill">{shapes.map((d, i) => <path key={i} d={d} />)}</g>
      <g className="arlu-art-detail">{details.map((d, i) => <path key={i} d={d} />)}</g>
      {sheaths.map((s, i) => <Sheath key={i} {...s} id={`arlu-sheath-${i}`} />)}
    </g>
  )
})


/** Myelin wrap: crossing helical strokes clipped to one sheath, read as a woven cable. */
function Sheath({ x, y, w, h, id }) {
  const strokes = []
  for (let k = -w; k < h + w; k += 7) {
    strokes.push(`M ${x} ${f1(y + k)} q ${w / 2} 6 ${w} ${f1(w * 0.55)}`)
    strokes.push(`M ${x + w} ${f1(y + k)} q ${-w / 2} 6 ${-w} ${f1(w * 0.55)}`)
  }
  return (
    <g>
      <clipPath id={id}><path d={rounded(x, y, w, h, 10)} /></clipPath>
      <g clipPath={`url(#${id})`} className="arlu-art-weave">
        {strokes.map((d, i) => <path key={i} d={d} />)}
      </g>
    </g>
  )
}
