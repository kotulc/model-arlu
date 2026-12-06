/**
 * Textbook-style neuron illustration, oriented vertically: dendrites rise under the weights
 * grid, the soma sits mid-figure, and a myelinated axon descends to terminals above the output.
 * Geometry is generated once from fixed seeds, so every render is identical.
 */
import { memo } from 'react'


// Figure layout shared with the data overlays (viewBox units). The four overlays sit on the
// rows of the State panels beside the figure: x by p, weights by w, R by z, y by window error E.
// The input fills its whole row: label level with the panel caption, grid down to the plot base.
export const LAYOUT = {
  width: 400, height: 792,
  input: { x: 142, y: 72, size: 116 },
  weights: { x: 149, y: 272, size: 102 },
  soma: { cx: 200, cy: 480, rx: 60, ry: 44 },
  R: { x: 34, y: 458, w: 332, h: 101 },
  axon: { x: 200, top: 516, myelin: 568, bottom: 612 },
  out: { x: 34, y: 644, w: 332, h: 102 },
}

// Apical crown: a dome of tips around the input screen, filled densely like a tree canopy
const CROWN = { cx: 200, cy: 296, rx: 182, ry: 140, floor: 392, spacing: 28 }
const TERMINAL_TIPS = [[152, 618], [172, 624], [192, 627], [208, 627], [228, 624], [248, 618]]
const SHEATHS = 1, NODE_GAP = 7, SHEATH_W = 26


/** Build every outline shape and detail stroke once. */
function build() {
  const rand = seeded(7), shapes = [], details = []
  const { soma, axon } = LAYOUT

  // Dendrites: a branching crown rising to the grid
  tree([soma.cx, soma.cy - soma.ry + 6], crown_tips(rand), shapes, details, rand, 1.5, true, 3)

  // Soma and axon hillock tapering into the axon core
  shapes.push(ellipse(soma.cx, soma.cy, soma.rx, soma.ry))
  shapes.push(tube([axon.x, axon.top - 14], [axon.x, axon.top + 8], [axon.x, axon.top + 32],
    40, 9))
  shapes.push(tube([axon.x, axon.top], [axon.x, (axon.top + axon.bottom) / 2], [axon.x,
    axon.bottom], 8, 7))

  // Myelin sheaths separated by nodes of Ranvier, below the resource plot
  const top = axon.myelin, span = axon.bottom - 6 - top
  const len = (span - (SHEATHS - 1) * NODE_GAP) / SHEATHS
  const sheaths = []
  for (let i = 0; i < SHEATHS; i++) {
    const y = top + i * (len + NODE_GAP)
    sheaths.push({ x: axon.x - SHEATH_W / 2, y, w: SHEATH_W, h: len })
    shapes.push(rounded(axon.x - SHEATH_W / 2, y, SHEATH_W, len, 7))
  }

  // Axon terminals ending in boutons
  tree([axon.x, axon.bottom], TERMINAL_TIPS, shapes, details, rand, 1.1, false)
  for (const [x, y] of TERMINAL_TIPS) shapes.push(ellipse(x, y + 2, 6, 5))

  return { shapes, details, sheaths }
}


/**
 * Recursive branching from root to tips: group tips by direction from a branch point partway
 * toward their centroid, then branch toward each group (`ways` groups at this level, then 2).
 */
function tree(root, tips, shapes, details, rand, scale, spines = true, ways = 2) {
  const width = n => scale * (1.4 + 1.5 * Math.sqrt(n))

  if (tips.length === 1) {
    const tip = tips[0]
    shapes.push(tube(root, bend(root, tip, rand), tip, width(1), 1.4))
    if (spines) details.push(...spine_marks(root, tip, rand))
    return
  }

  // Branch point partway toward the centroid of this subtree's tips
  const cx = tips.reduce((s, t) => s + t[0], 0) / tips.length
  const cy = tips.reduce((s, t) => s + t[1], 0) / tips.length
  const f = 0.34 + 0.14 * rand()
  const node = [root[0] + (cx - root[0]) * f + (rand() - 0.5) * 8, root[1] + (cy - root[1]) * f]
  const w = width(tips.length)

  shapes.push(tube(root, bend(root, node, rand), node, w, w * 0.88))
  shapes.push(ellipse(node[0], node[1], w * 0.46, w * 0.46))

  // Sort by angle around the branch point and split into contiguous groups
  const angle = t => Math.atan2(t[1] - node[1], t[0] - node[0])
  const sorted = [...tips].sort((a, b) => angle(a) - angle(b))
  const k = Math.min(ways, sorted.length)
  for (let g = 0; g < k; g++) {
    const part = sorted.slice(Math.round(g * sorted.length / k), Math.round((g + 1) * sorted.length / k))
    tree(node, part, shapes, details, rand, scale, spines)
  }
}


/** Scatter crown tips inside the dome, at least `spacing` apart, clear of the input screen. */
function crown_tips(rand) {
  const { cx, cy, rx, ry, floor, spacing } = CROWN, { input } = LAYOUT, tips = []

  for (let i = 0; i < 4000; i++) {
    const x = cx + (rand() * 2 - 1) * rx, y = cy + (rand() * 2 - 1) * ry
    const inside = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1 && y < floor
    const screen = x > input.x - 14 && x < input.x + input.size + 14 && y < input.y + input.size + 16
    const crowded = tips.some(t => Math.hypot(t[0] - x, t[1] - y) < spacing)
    if (inside && !screen && !crowded) tips.push([x, y])
  }
  return tips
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
      <clipPath id={id}><path d={rounded(x, y, w, h, 7)} /></clipPath>
      <g clipPath={`url(#${id})`} className="arlu-art-weave">
        {strokes.map((d, i) => <path key={i} d={d} />)}
      </g>
    </g>
  )
}
