/**
 * Experiment presets for model v2: a stimulus protocol plus parameter overrides, with the
 * result recorded from the Python model (docs/studies/v2-baseline). With the default rhythm
 * (10 s period, phase 0), sin > 0 from 0–5 s and sin < 0 from 5–10 s of each period.
 */

/** One stimulus block: pattern shown `duration` s every `period` s from `onset`, for `length` s. */
export function block(pattern, length, period = 10, duration = 2, amplitude = 1, onset = 0) {
  return { pattern, length, duration, period, amplitude, onset }
}


export const PRESETS = [
  { name: 'Sustained input', blocks: [block('flash', 1800, 1800, 1800)],
    about: 'Thirty minutes of continuous whole-field input.',
    result: 'Fires constantly until R drains to 0.02, where R·Σwx falls below the threshold; '
      + 'each window prunes all weights until, after ~770 s, firing settles at the target '
      + '25% with R̄ = 0.50 and w = 0.02.' },
  { name: 'Slow window', blocks: [block('flash', 1800, 1800, 1800)], params: { W: 50 },
    about: 'The same input with 50 s learning windows.',
    result: 'Same direction, ten times fewer updates: after 1800 s w is only down to 0.27 and '
      + 'the cell still drains to the floor (R̄ = 0.03).' },
  { name: 'Phase-aligned flashes', blocks: [block('flash', 1200, 10, 2, 1, 1.5)],
    about: 'Flashes (2 s every 10 s) centered on the positive peak of the rhythm.',
    result: 'Fires through every flash, but each drains only 0.2 (R̄ = 0.60): slightly '
      + 'under-active, so the positive rhythm grows weights (0.5 → 0.56).' },
  { name: 'Anti-phase flashes', blocks: [block('flash', 1200, 10, 2, 1, 6.5)],
    about: 'The same flashes centered on the negative peak.',
    result: 'Same firing and R̄, but the rhythm is negative: weights fall to 0.33.' },
  { name: 'Contradiction', blocks: [block('flash', 600, 10, 2, 1, 1.5),
    block('flash', 600, 10, 2, 1, 6.5), block('off', 100)],
    about: 'Positive-phase flashes, then negative-phase flashes, then rest.',
    result: 'w rises to 0.53, falls to 0.44, and holds at rest: no stimulus, no learning.' },
  { name: 'Sparse dot', blocks: [block('dot', 1200, 10, 2, 1, 1.5)],
    about: 'The orbiting dot (at most 4 px) at the positive phase.',
    result: 'Too small to drain R (R̄ = 0.66), so the pixels it crosses grow (up to 0.86), '
      + 'while pixels it never crosses decay (mean w 0.45).' },
  { name: 'Noise', blocks: [block('noise', 1200)],
    about: 'Random pixels (20% lit), 2 s every 10 s.',
    result: 'Fires through every presentation (R̄ = 0.60); each pixel is unused most of '
      + 'the time, so decay outweighs growth: w 0.34.' },
  { name: 'Stimulus cycle', blocks: [block('cycle', 1200)],
    about: 'Flash, loom, bar, dot, noise in turn.',
    result: 'Under-active (R̄ = 0.67): pixels used often grow and rarely used ones decay, '
      + 'spreading weights from 0.34 to 0.59.' },
]
