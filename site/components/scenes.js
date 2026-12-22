/** Scene world for the space-time dashboard, one run: a port of scripts/scenes.py with its own random
 * numbers. Patterned objects move over a textured background and bounce off the walls and fixed obstacles;
 * frames are 0..1, one plane per color, channel-major (Z × n × n). */
import { seeded } from './random.js'


export const SPAN = 5  // largest object side


/** A new world for options o (size, objects, sides, fill, skin, speed, blocks, texture, scroll, colors,
 * swap) and a seed. Returns { frame, step, fresh } where step() moves one step and fresh says whether an
 * object was replaced in it. */
export function scene(o, seed) {
  const random = seeded(seed), n = o.size, N = n * n, Z = o.colors
  const draw = (lo = 0, hi = 1) => lo + (hi - lo) * random()
  const block = new Uint8Array(N), back = new Float32Array(Z * N)
  for (let b = 0; b < o.blocks; b++) {  // fixed rectangles with sides 2..4
    const [h, w] = [Math.floor(draw(2, 5)), Math.floor(draw(2, 5))]
    const [top, left] = [Math.floor(random() * (n - h + 1)), Math.floor(random() * (n - w + 1))]
    for (let r = top; r < top + h; r++) for (let c = left; c < left + w; c++) block[r * n + c] = 1
  }
  for (let j = 0; j < Z * N; j++) back[j] = block[j % N] ? 0.5 : o.texture * random()

  // The flat pixels an object covers at pos, and whether any of them is off the grid
  const cells = (obj, pos) => {
    const out = []
    let off = false
    for (let k = 0; k < SPAN * SPAN; k++) {
      if (!obj.mask[k]) continue
      const r = Math.floor(pos[0]) + Math.floor(k / SPAN), c = Math.floor(pos[1]) + k % SPAN
      if (r < 0 || r >= n || c < 0 || c >= n) off = true
      else out.push(r * n + c)
    }
    return [out, off]
  }
  const hits = (obj, pos) => {
    const [out, off] = cells(obj, pos)
    return off || out.some(j => block[j])
  }

  // A new object: size, mask, pattern, speed, one of 8 directions, a free place
  const reset = obj => {
    const [h, w] = [Math.floor(draw(o.sides[0], o.sides[1] + 1)), Math.floor(draw(o.sides[0], o.sides[1] + 1))]
    obj.mask = Uint8Array.from({ length: SPAN * SPAN }, (_, k) =>
      Math.floor(k / SPAN) < h && k % SPAN < w && random() < o.fill)
    obj.mask[0] = 1
    let way = Math.floor(random() * 8)
    if (way >= 4) way += 1
    const speed = draw(o.speed[0], o.speed[1])
    obj.vel = [speed * (Math.floor(way / 3) - 1), speed * (way % 3 - 1)]
    obj.skin = Float32Array.from({ length: SPAN * SPAN }, () => 1 - o.skin * random())
    obj.left = Math.floor(draw(40, 80))
    if (Z > 1) obj.hue = Math.floor(random() * Z)
    for (let t = 0; t < 20; t++) {  // draw places until free
      obj.pos = [random() * n, random() * n]
      if (!hits(obj, obj.pos)) break
    }
  }
  const objects = Array.from({ length: o.objects }, () => {
    const obj = { hue: 0 }
    reset(obj)
    return obj
  })

  const world = { fresh: false, n, Z }
  world.frame = () => {
    const x = back.slice()
    for (const obj of objects) {  // later objects on top; an object is dark in the other colors
      const [out] = cells(obj, obj.pos)
      let i = 0
      for (let k = 0; k < SPAN * SPAN; k++) {
        if (!obj.mask[k]) continue
        const r = Math.floor(obj.pos[0]) + Math.floor(k / SPAN), c = Math.floor(obj.pos[1]) + k % SPAN
        if (r < 0 || r >= n || c < 0 || c >= n) continue
        for (let z = 0; z < Z; z++) x[z * N + out[i]] = z === obj.hue ? obj.skin[k] : 0
        i++
      }
    }
    return x
  }
  world.step = () => {
    world.fresh = false
    for (const obj of objects) {
      let touch = false
      for (let a = 0; a < 2; a++) {  // axis by axis; a blocked axis reverses and waits a step
        const pos = obj.pos.slice()
        pos[a] += obj.vel[a]
        const hit = hits(obj, pos)
        if (hit && obj.vel[a] !== 0) obj.vel[a] = -obj.vel[a]
        if (!hit) obj.pos = pos
        touch ||= hit
      }
      if (o.swap === 'always' || (o.swap === 'hit' && touch)) obj.hue = (obj.hue + 1) % Z
      obj.left -= 1
      if (obj.left <= 0) {
        reset(obj)
        world.fresh = true
      }
    }
    if (o.scroll) {  // the background rolls one pixel right
      const old = back.slice()
      for (let j = 0; j < Z * N; j++) back[j] = old[j - (j % n) + ((j % n) + n - 1) % n]
    }
  }
  return world
}
