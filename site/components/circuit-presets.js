/** Experiments for the circuit dashboard. Results are shares of 40 random circuits (20 for the return
 * of a puzzle) that pass the test, measured from circuit.js; the card loads one of them. */


/** One phase: a puzzle and how many steps it lasts. */
export function phase(puzzle, length) { return { puzzle, length } }


// `traits` replace those drawn with the seed
export const PRESETS = [
  { name: 'XOR', seed: 0, phases: [phase('xor', 12000)],
    about: 'On when exactly one input is on. One cell alone can’t do it.',
    result: '100% of random circuits pass, half of them 95% right within about 400 steps.' },
  { name: 'XOR with a single cell', seed: 0, traits: { size: 1 }, phases: [phase('xor', 12000)],
    about: 'The same puzzle for a circuit of one cell. Then raise the number of cells.',
    result: '0% pass with one cell, 100% with two or more: a useless cell is renewed until it helps.' },
  { name: 'Flip on each pulse', seed: 0, phases: [phase('toggle', 12000)],
    about: 'The answer depends on all pulses so far, so the circuit must keep a state.',
    result: '95% pass. It reads its own last outputs (dashed lines) to remember.' },
  { name: '3 steps ago, no delays', seed: 0, traits: { far: 1 }, phases: [phase('delay 3', 12000)],
    about: 'Repeat the input from 3 steps ago, when cells correct only the last step or the present.',
    result: '7% pass: nothing tells a cell that what it did 3 steps ago mattered.' },
  { name: '3 steps ago, with delays', seed: 0, traits: { far: 6 }, phases: [phase('delay 3', 12000)],
    about: 'The same circuit, but each cell also corrects an earlier step, up to 6 back.',
    result: '100% pass, half of them 95% right within 200 steps.' },
  { name: 'Parity of 4', seed: 0, phases: [phase('parity 4', 12000)],
    about: 'On when an odd number of four inputs is on. The hardest of the twelve puzzles.',
    result: '42% pass in 12,000 steps, the rest are slower. A population finds the quick ones.' },
  { name: 'A puzzle comes back', seed: 0,
    phases: [phase('xor', 6000), phase('choose', 6000), phase('xor', 6000)],
    about: 'XOR, then another puzzle on the same inputs, then XOR again.',
    result: 'XOR is forgotten: 64% right in its first 200 steps back. Then it is learned again.' },
]
