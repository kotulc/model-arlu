/**
 * Experiment presets for model v1: a stimulus protocol plus parameter overrides, with the
 * result recorded from the Python model (docs/studies/v1-baseline). With the default
 * preference (10 s period, phase 0), p > 0 from 0–5 s and p < 0 from 5–10 s of each period.
 */

/** One stimulus block: pattern shown `duration` s every `period` s from `onset`, for `length` s. */
export function block(pattern, length, period = 10, duration = 2, amplitude = 1, onset = 0) {
  return { pattern, length, duration, period, amplitude, onset }
}


export const PRESETS = [
  { name: 'Phase-aligned flashes', blocks: [block('flash', 300, 10, 2, 1, 1.5)],
    about: 'Flashes centered on the positive peak of the preference.',
    result: 'Weights rise together from 0.5 to 0.71; firing never changes (20% of the time).' },
  { name: 'Anti-phase flashes', blocks: [block('flash', 300, 10, 2, 1, 6.5)],
    about: 'The same flashes, centered on the negative peak.',
    result: 'Weights fall from 0.5 to 0.29; firing barely changes, so learning does not '
      + 'depend on it.' },
  { name: 'Contradiction', blocks: [block('flash', 200, 10, 2, 1, 1.5),
    block('flash', 200, 10, 2, 1, 6.5), block('off', 100)],
    about: 'Positive-phase flashes, then negative-phase flashes, then rest.',
    result: 'w rises to 0.66, falls to 0.48, and keeps falling to 0.38 at rest while '
      + 'leftover negative tags are consumed.' },
  { name: 'Sustained input', blocks: [block('flash', 120, 600, 120), block('off', 300)],
    about: 'Two minutes of continuous whole-field input, then rest.',
    result: 'R drains to the threshold (0.2) and y chatters on and off there; after the '
      + 'input ends, leftover tags pull w from 0.51 to 0.44.' },
  { name: 'Sparse dot', blocks: [block('dot', 300, 10, 2, 1, 1.5)],
    about: 'The orbiting dot (at most 4 px) at the positive phase.',
    result: 'Never fires (4 px < θ = 10), yet its pixels reach w ≈ 1: few tags share the '
      + 'whole allocation.' },
  { name: 'One-sided preference', blocks: [block('flash', 300, 10, 2, 1, 6.5)],
    params: { b: 1 }, about: 'Anti-phase flashes with bias b = 1.',
    result: 'p ≥ 0 at every phase, so even anti-phase flashes potentiate (w 0.5 → 0.63).' },
  { name: 'Phase drift', blocks: [block('flash', 600, 11)],
    about: 'Flashes every 11 s against the 10 s preference.',
    result: 'Each flash lands 1 s later in phase; w beats around 0.52 with a 110 s period.' },
  { name: 'Stimulus cycle', blocks: [block('cycle', 300)], params: { s: 0.03 },
    about: 'Flash, loom, bar, dot, noise in turn, with a lower threshold (s = 0.03).',
    result: 'All patterns start at a positive phase, so all potentiate (w mean 0.73).' },
]
