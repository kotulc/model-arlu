/** Experiments for the flow dashboard. Results are measured in Python with scripts/flow.py (128 unseen scenes,
 * 4 copies trained for 1,500 steps), so they hold for many scenes, not just the one shown. */


/** The weights the dashboard can load (site/assets/flow), by what they were trained on. */
export const MODELS = { objects: 'Moving objects', fast: 'Fast objects', switch: 'Objects that change color on a hit',
  speeds: 'Mixed speeds' }

/** The scene of the standard experiment; presets change parts of it. */
export const WORLD = { size: 20, objects: 2, sides: [2, 5], fill: 0.9, skin: 0.5, speed: [1, 1], blocks: 2,
  texture: 0.3, scroll: 0, swap: 'none' }

const see = length => ({ mode: 'see', length })
const blind = length => ({ mode: 'blind', length })
const BLOCKS = [see(100), blind(8), see(30)]


export const PRESETS = [
  { name: 'Moving objects', model: 'objects', blocks: BLOCKS,
    about: 'Two patterned objects bounce off the walls and two obstacles over a faint pattern. The cells '
      + 'have learned from 1,500 frames; they see 100 steps, then run 8 steps blind.',
    result: '0.74 of the arriving value lands right one step ahead, 0.26 after 8 steps blind.' },
  { name: 'Fast objects: clusters at work', model: 'fast', world: { speed: [2, 2] }, blocks: BLOCKS,
    about: 'Objects move 2 pixels a step, but a cell can only send its value 1 pixel. To keep up, it has to go '
      + 'along with its cluster: watch the purple share.',
    result: '0.61 one step ahead with clusters, 0.43 for a model trained without them.' },
  { name: 'No listening', model: 'objects', rounds: 0, blocks: BLOCKS,
    about: 'The same cells decide without rounds of hearing what their neighbors intend.',
    result: 'One step ahead drops from 0.74 to 0.63, 8 steps blind from 0.26 to 0.13. With 8 rounds instead of the '
      + '2 it was trained with: 0.74 and 0.26, so more rounds are stable but add nothing.' },
  { name: 'Running blind', model: 'objects', blocks: [see(40), blind(40), see(20)],
    about: 'After 40 steps of seeing, the model runs on its own forecasts for 40 steps.',
    result: 'Nothing is trained to look ahead: 0.74, 0.65, 0.47, 0.26 after 1, 2, 4, 8 steps. Objects blur but '
      + 'keep their value, because value only moves.' },
  { name: 'A bigger grid', model: 'objects', world: { size: 32, objects: 4 }, blocks: BLOCKS,
    about: 'The same weights, trained on 20 × 20, run on 32 × 32 with four objects.',
    result: '0.78 one step ahead and 0.32 after 8: as good or better. Every cell shares the weights, so grid size '
      + 'does not matter.' },
  { name: 'Changing color', model: 'switch', world: { swap: 'hit' }, blocks: BLOCKS,
    about: 'Objects take the other color whenever they hit a wall or an obstacle. Cells also see the frame and the '
      + 'grid’s edge, so they can see a hit coming.',
    result: 'On objects as they switch, 0.50 of the value arrives in the right place and color; over everything '
      + 'that moves, 0.62.' },
  { name: 'Strong background', model: 'objects', world: { texture: 0.6 }, blocks: BLOCKS,
    about: 'The background pattern is twice as strong as in training.',
    result: '0.54 one step ahead, 0.15 after 8. An object covering the pattern hides it, and one value per cell '
      + 'cannot keep both.' },
  { name: 'Untrained: moving background', model: 'objects', world: { scroll: 1 }, blocks: BLOCKS,
    about: 'The background rolls one pixel right every step, which these cells never saw in training.',
    result: 'One step ahead falls to 0.41, from 0.74: moving things are familiar, a whole moving background is not.' },
  { name: 'Weak spot: mixed speeds', model: 'speeds', world: { speed: [0.5, 1] }, blocks: BLOCKS,
    about: 'Objects move 0.5 to 1 pixel a step, so a slow one jumps only every other step.',
    result: '0.46 one step ahead, 0.12 after 8. The cell has to time the jump from what it remembers.' },
]
