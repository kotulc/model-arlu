/** Experiments for the cell dashboard, with results measured from cell.js. Estimates are means over
 * the presentations of the last 20 s of a block. */


/** One block: a pattern and its target, shown 1 s every 2 s, for `length` s. */
export function block(pattern, length, target = 0, learn = true, amplitude = 1) {
  return { pattern, length, target, learn, amplitude, period: 2, duration: 1, onset: 0 }
}


export const PRESETS = [
  { name: 'Two answers', params: {},
    blocks: [block('top', 60, 0.9), block('bottom', 60, 0.3), block('top', 20, 0.9, false),
      block('bottom', 20, 0.3, false)],
    about: 'Top half means 0.9, bottom half 0.3. Then both again with learning off.',
    result: 'Both are learned. Tested later, the cell still says 0.87 and 0.30: the second lesson '
      + 'barely touched the first, because they share only the bias.' },
  { name: 'The truth changes', params: {},
    blocks: [block('flash', 120, 0.8), block('flash', 120, 0.2)],
    about: 'The same stimulus changes its meaning after two minutes, without notice.',
    result: 'Surprised for 18% of the first 10 s after the change, then relearned. The old answer is '
      + 'overwritten: nothing protects it.' },
  { name: 'Surprise without learning', params: {},
    blocks: [block('flash', 120, 0.8), block('flash', 20, 0.2, false),
      block('flash', 20, 0.8, false)],
    about: 'The same change, but learning is switched off from outside.',
    result: 'Surprised at every presentation while the truth differs, and calm again once the old '
      + 'truth returns. What it knew is intact.' },
  { name: 'Something new', params: {},
    blocks: [block('top', 180, 0.8), block('bar', 20, 0.8, false),
      block('bottom', 20, 0.8, false), block('top', 20, 0.8, false)],
    about: 'A cell that knows only the top half meets two new patterns.',
    result: 'Surprised by the bar and by the bottom half (100%), not by the familiar top (0%).' },
  { name: 'AND: one cell is enough', params: {},
    blocks: [block('and', 300), block('top', 20, 0, false), block('bottom', 20, 0, false),
      block('flash', 20, 1, false)],
    about: 'Top half 0, bottom half 0, both together 1.',
    result: 'Says 0.25 for each half and 0.78 for both: on the right side of one half every time, '
      + 'though not exact.' },
  { name: 'XOR: one cell fails', params: {},
    blocks: [block('xor', 300), block('top', 20, 1, false), block('bottom', 20, 1, false),
      block('flash', 20, 0, false)],
    about: 'Top half 1, bottom half 1, both together 0.',
    result: 'Says 0.26, 0.26, and 0.77: all wrong, because two halves can only add up. It takes '
      + 'several cells: see the circuit dashboard.' },
  { name: 'Heavy noise', params: { sigma: 0.5 },
    blocks: [block('top', 120, 0.8), block('bottom', 60, 0.8)],
    about: 'Every pixel carries noise half as strong as the stimulus.',
    result: 'Still learned: mean error 0.04 to 0.06, against 0.01 with the usual noise.' },
]
