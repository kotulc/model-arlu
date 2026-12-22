/** Experiments for the space-time dashboard. Results are measured in Python with scripts/routing.py
 * (test: 128 unseen scenes, 4 trained copies), so they hold for many scenes, not just the one shown. */


/** The weights the dashboard can load (site/assets/spacetime), by what they were trained on. */
export const MODELS = { objects: 'Moving objects', switch: 'Objects that change color on a hit',
  memory: 'Two colors, with memory', speeds: 'Mixed speeds' }

/** The scene of the standard experiment; presets change parts of it. */
export const WORLD = { size: 20, objects: 2, sides: [2, 5], fill: 0.9, skin: 0.5, speed: [1, 1], blocks: 2,
  texture: 0.3, scroll: 0, swap: 'none' }

const see = length => ({ mode: 'see', length })
const blind = length => ({ mode: 'blind', length })


export const PRESETS = [
  { name: 'Moving objects', model: 'objects', blocks: [see(100), blind(8), see(30)],
    about: 'Two patterned objects bounce off the walls and two obstacles over a faint pattern. The cells '
      + 'have learned from 3,000 frames; they see 100 steps, then run 8 steps blind.',
    result: '0.80 of the arriving value lands right one step ahead, 0.31 after 8 steps blind. After only '
      + '300 frames: 0.73 and 0.22.' },
  { name: 'No listening', model: 'objects', rounds: 0, blocks: [see(100), blind(8), see(30)],
    about: 'The same cells decide alone: no rounds of hearing their neighbors’ shares.',
    result: 'One step ahead drops to 0.63, 8 steps blind to 0.10. With 8 rounds instead of the 2 it was '
      + 'trained with: 0.76 and 0.28, so more rounds are stable but add nothing.' },
  { name: 'Running blind', model: 'objects', blocks: [see(40), blind(40), see(20)],
    about: 'After 40 steps of seeing, the model runs on its own forecasts for 40 steps.',
    result: 'Nothing is trained to look ahead: 0.80, 0.71, 0.54, 0.31 after 1, 2, 4, 8 steps. Objects blur '
      + 'but keep their value, because value only moves.' },
  { name: 'A bigger grid', model: 'objects', world: { size: 32, objects: 4 },
    blocks: [see(100), blind(8), see(30)],
    about: 'The same weights, trained on 20 × 20, run on 32 × 32 with four objects.',
    result: '0.81 one step ahead and 0.39 after 8: as good or better. Every cell shares the weights, so '
      + 'grid size does not matter.' },
  { name: 'Changing color', model: 'switch', world: { swap: 'hit' }, blocks: [see(100), blind(8), see(30)],
    about: 'Objects take the other color whenever they hit a wall or an obstacle. Cells also see the frame '
      + 'and the grid’s edge, so they can see a hit coming.',
    result: 'On objects as they switch, 0.55 of the value arrives in the right color, against 0.15 when '
      + 'colors are locked.' },
  { name: 'What is behind', model: 'memory', blocks: [see(100), blind(8), see(30)],
    about: 'Two colors, each with its own background pattern. Each cell remembers what it saw when it was '
      + 'last quiet, and learns when to bring it back as an object leaves.',
    result: 'Behind a leaving object, 0.59 of the background is restored (0.15 without memory). Rollouts '
      + 'gain little: 0.30 against 0.29 after 8 steps.' },
  { name: 'Strong background', model: 'objects', world: { texture: 0.6 }, blocks: [see(100), blind(8), see(30)],
    about: 'The background pattern is twice as strong as in training.',
    result: '0.70 one step ahead, 0.27 after 8. An object covering the pattern hides it, and one value per '
      + 'cell cannot keep both.' },
  { name: 'Untrained: moving background', model: 'objects', world: { scroll: 1 },
    blocks: [see(100), blind(8), see(30)],
    about: 'The background rolls one pixel right every step, which these cells never saw in training.',
    result: 'One step ahead falls to 0.39, from 0.80: the cells learn what they are shown, and a moving '
      + 'background is new to them.' },
  { name: 'Weak spot: mixed speeds', model: 'speeds', world: { speed: [0.5, 1] },
    blocks: [see(100), blind(8), see(30)],
    about: 'Objects move 0.5 to 1 pixel a step, so a slow one jumps only every other step.',
    result: '0.53 one step ahead, 0.16 after 8; backprop with 5 layers gets 0.62. A 3 × 3 cell has to time '
      + 'the jump.' },
]
