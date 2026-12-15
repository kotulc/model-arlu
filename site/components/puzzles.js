/** The twelve logic, state, and delay puzzles of scripts/memory.py and scripts/grow.py. */


// Per puzzle: label; names of the inputs; chance that each is on; opening input, which sets a known
// state; first state; next state from state and inputs; answer from the state
const later = k => [Array(k + 1).fill(0), (m, x) => [x, ...m.slice(0, k)], m => m[k]]
export const PUZZLES = {
  'xor': ['XOR', ['a', 'b'], [.5, .5], [0, 0], 0, (m, a, b) => a ^ b, m => m],
  'choose': ['Choose a or b', ['pick', 'a', 'b'], [.5, .5, .5], [0, 0, 0], 0,
    (m, s, a, b) => s ? a : b, m => m],
  'parity 4': ['Parity of 4', ['a', 'b', 'c', 'd'], [.5, .5, .5, .5], [0, 0, 0, 0], 0,
    (m, a, b, c, d) => a ^ b ^ c ^ d, m => m],
  'hold': ['Hold a switch', ['on', 'off'], [.15, .15], [0, 1], 0,
    (m, on, off) => off ? 0 : m | on, m => m],
  'store': ['Store a value', ['put', 'value'], [.3, .5], [1, 0], 0,
    (m, put, v) => put ? v : m, m => m],
  'toggle': ['Flip on each pulse', ['flip', 'clear'], [.3, .1], [0, 1], 0,
    (m, flip, clear) => clear ? 0 : m ^ flip, m => m],
  'count 3': ['Count to 3', ['one', 'clear'], [.4, .1], [0, 1], 0,
    (m, one, clear) => clear ? 0 : (m + one) % 3, m => +(m === 0)],
  'change': ['Spot a change', ['x'], [.5], [0], [0, 0], (m, x) => [x, m[0]], m => m[0] ^ m[1]],
  'delay 1': ['1 step ago', ['x'], [.5], [0], ...later(1)],
  'delay 2': ['2 steps ago', ['x'], [.5], [0], ...later(2)],
  'delay 3': ['3 steps ago', ['x'], [.5], [0], ...later(3)],
  'delay 5': ['5 steps ago', ['x'], [.5], [0], ...later(5)],
}


/** Names of a puzzle's inputs. */
export function inputs(name) { return PUZZLES[name][1] }


/** A source of one puzzle's steps: each call returns inputs x (C values; unused ones off) and the
 * true answer, -1 or +1. */
export function stream(name, C, random) {
  const [, , chance, opening, first, next, answer] = PUZZLES[name]
  let m = first, t = 0
  return () => {
    const bits = t++ ? chance.map(p => +(random() < p)) : opening
    m = next(m, ...bits)
    return { x: Float64Array.from({ length: C }, (_, i) => (bits[i] ? 1 : -1)),
      truth: 2 * answer(m) - 1 }
  }
}
