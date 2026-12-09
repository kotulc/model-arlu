/**
 * Experiment presets for model v3: a stimulus protocol plus parameter or initial-state
 * overrides, with results measured from this browser model. Presets start from uniform weights
 * w0 = 0.5 unless noted. Firing rates are the share of stimulus time spent firing: first 10 s →
 * last 60 s of a block.
 */

/** One stimulus block: pattern shown `duration` s every `period` s from `onset`, for `length` s. */
export function block(pattern, length, period = 10, duration = 2, amplitude = 1, onset = 0) {
  return { pattern, length, duration, period, amplitude, onset }
}

const UNIFORM = { w0: 0.5, spread: 0 }
// Rest, top-half flashes, rest, then a new pattern and the familiar one
const PACED = [block('off', 120), block('top', 600), block('off', 120), block('bottom', 60),
  block('top', 60)]


export const PRESETS = [
  { name: 'Habituation & novelty', params: UNIFORM,
    blocks: [block('top', 120, 120, 120), block('bottom', 120, 120, 120),
      block('top', 120, 120, 120), block('off', 60), block('top', 120, 120, 120)],
    about: 'Top half held on, then bottom half, top again, a pause, and top once more.',
    result: 'Each new half bursts (100%), then settles into a rhythm, about 0.8 s of firing '
      + 'every 2.4 s (32%). The top half bursts again on return (100%: forgotten toward the '
      + 'strong starting weights while the bottom half drove firing), but after relearning it '
      + 'stays familiar through the pause (42%) and settles at 32%.' },
  { name: 'Sustained input', params: UNIFORM, blocks: [block('flash', 1200, 1200, 1200)],
    about: 'Twenty minutes of continuous whole-field input.',
    result: 'Bursts at onset, then fires in a regular rhythm: 0.8 s on every 2.4 s (32%); '
      + 'weights 0.01.' },
  { name: 'Slow rhythm', params: { ...UNIFORM, beta: 0.2 },
    blocks: [block('flash', 600, 600, 600)],
    about: 'Ten minutes of continuous input to a cell with wider hysteresis (β = 0.2).',
    result: 'A slower rhythm at a similar rate: 3.7 s on every 9.7 s (37%).' },
  { name: 'Periodic flashes', params: UNIFORM, blocks: [block('flash', 1200)],
    about: 'Whole-field flashes, 2 s every 10 s.',
    result: 'Fires through the first flashes, then 45% of each flash; weights 0.01.' },
  { name: 'Flashes, then rest', params: UNIFORM,
    blocks: [block('flash', 300), block('off', 120), block('flash', 120)],
    about: 'Flashes, two minutes of rest, then flashes again.',
    result: '100% → 45% of each flash; after two minutes of rest the flashes fire 88% again, '
      + 'settling at 45%.' },
  { name: 'Sparse dot', params: UNIFORM, blocks: [block('dot', 1200)],
    about: 'The orbiting dot (at most 4 px), 2 s every 10 s.',
    result: 'Fires through the first presentations, then 52%, whenever enough of the dot is '
      + 'lit; crossed pixels reach 0.5.' },
  { name: 'Sparse dot, random start', params: { w0: 0, spread: 1 }, blocks: [block('dot', 1200)],
    about: 'The same dot from weights uniform in [−1, 1] (the dashboard default).',
    result: 'Fires 5% at first, 52% by the end; unused weights keep their initial spread.' },
  { name: 'Noise', params: UNIFORM, blocks: [block('noise', 1200)],
    about: 'Random pixels (20% lit), 2 s every 10 s.',
    result: 'Firing falls from 100% to 81%: each frame is new, and unused pixels are '
      + 'forgotten while it fires; weights 0.05 [0.01, 0.11].' },
  { name: 'Stimulus cycle', params: UNIFORM, blocks: [block('cycle', 1200)],
    about: 'Flash, loom, bar, dot, noise in turn.',
    result: 'Firing falls from 100% to 39% of stimulus time; weights 0.03 [−0.12, 0.38].' },
  { name: 'Stimulus cycle, random start', params: { w0: 0, spread: 1 },
    blocks: [block('cycle', 1200)],
    about: 'The same cycle from weights uniform in [−1, 1].',
    result: 'Silent at first (the random weights cancel), then 47%; unused weights keep '
      + 'their spread.' },
  { name: 'Pacemaker', params: { ...UNIFORM, b: 1.1 }, blocks: PACED,
    about: 'A cell with bias above 1 (b = 1.1): rest, top-half flashes, rest, the new bottom '
      + 'half, then the top again.',
    result: 'Fires on its own every 8.7 s; locks to the flashes (every 10 s, 45% of each), '
      + 'returns to 8.7 s at rest; the new half fires 100%, and the top half, partly '
      + 'forgotten meanwhile, 100% → 73%.' },
  { name: 'Pacemaker, novelty detector', params: { ...UNIFORM, b: 1.2 }, blocks: PACED,
    about: 'The same protocol with a stronger bias (b = 1.2).',
    result: 'Fires on its own every 5.1 s and keeps that rhythm through the flashes, which '
      + 'habituate to 13%; the new half fires 100%, and the top half, partly forgotten '
      + 'meanwhile, 100% → 73%.' },
]
