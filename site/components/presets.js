/**
 * Experiment presets: a stimulus protocol plus parameter overrides, with the result recorded
 * in the findings at default parameters. Mirrors experiments in arlu/experiments.py.
 */

/** One stimulus block: pattern shown `duration` s every `period` s, for `length` s. */
export function block(pattern, length, period = 10, duration = 2, amplitude = 1) {
  return { pattern, length, duration, period, amplitude }
}


export const PRESETS = [
  { name: 'Habituation', blocks: [block('flash', 300)],
    about: 'Repeated whole-field flashes.',
    result: 'Response falls ~90% by the 5th flash, then settles near 12%.' },
  { name: 'Spontaneous recovery',
    blocks: [block('flash', 200), block('off', 200), block('flash', 100)],
    about: 'Habituate, rest, then flash again.',
    result: 'Response returns to 110% of naive; rehabituation is no faster.' },
  { name: 'Massed training', blocks: [block('flash', 120, 4)],
    about: '30 flashes, 4 s apart.',
    result: 'Little w gain: resources never refill between flashes.' },
  { name: 'Spaced training', blocks: [block('flash', 900, 30)],
    about: '30 flashes, 30 s apart.',
    result: '~26× the w gain of massed training, 3.6× per unit resource.' },
  { name: 'Suppression runaway', blocks: [block('flash', 300)], params: { c_p: 0.5 },
    about: 'Habituation with high plasticity cost.',
    result: 'Suppression’s own cost holds R down; h keeps growing and y stays at 0.' },
  { name: 'Unbounded growth', blocks: [block('flash', 1800, 30)],
    about: 'Spaced flashes for 30 minutes.',
    result: 'w keeps rising and y saturates: nothing bounds the weights yet.' },
  { name: 'Input specificity', blocks: [block('dot', 200), block('loom', 30)],
    params: { theta: 0.02 }, about: 'Habituate to the dot, then probe with the loom.',
    result: 'h builds only on the dot’s pixels, but too weakly to affect the loom.' },
  { name: 'Stimulus cycle', blocks: [block('cycle', 300)],
    about: 'Flash, loom, bar, dot, noise in turn, one per period.',
    result: 'Flash habituates far less (y ≈ 0.6 vs 0.09 repeated); bar and noise fall to '
      + '25–60% of naive, inheriting suppression from flash and loom.' },
]
