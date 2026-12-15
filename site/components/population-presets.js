/** Experiments for the population dashboard. Results are shares of random populations whose answer
 * passes the test (12 per setting, 20 for the changing puzzles), measured from circuit.js; the card
 * loads one of them. */
import { phase } from './circuit-presets'


const CHANGING = [phase('xor', 5000), phase('delay 5', 5000), phase('toggle', 5000),
  phase('delay 5', 5000)]

export { phase }
export const PRESETS = [
  { name: 'Many tries at a hard puzzle', params: { members: 24, seed: 1 },
    phases: [phase('parity 4', 12000)],
    about: '24 random circuits learn parity of 4 side by side. The one with the least recent error '
      + 'answers.',
    result: '12 of 12 populations pass, half of them 95% right within 3,000 steps. On average 14 '
      + 'of the 24 circuits would pass.' },
  { name: 'Few tries', params: { members: 4, seed: 1 }, phases: [phase('parity 4', 12000)],
    about: 'The same puzzle with 4 circuits.', result: '12 of 12 pass too, but half of them need 5,700 steps.' },
  { name: 'Down to one', params: { strategy: 'one', seed: 1 },
    phases: [phase('count 3', 12000)],
    about: 'Counting is learned slowly. The worst circuit is dropped every 300 steps until one is '
      + 'left.',
    result: '11 of 12 pass, the same as when all stay: a circuit renews its useless cells, so it '
      + 'rarely stays stuck.' },
  { name: 'Changing puzzles, one left', params: { strategy: 'one', seed: 6 }, phases: CHANGING,
    about: 'Four puzzles in a row, without notice. One circuit is left by the time the second starts.',
    result: 'Passes the four in 100%, 30%, 90%, and 25% of populations: one circuit alone is slow '
      + 'on “5 steps ago”.' },
  { name: 'Changing puzzles, all stay', params: { strategy: 'all', seed: 6 }, phases: CHANGING,
    about: 'The same puzzles; nobody is dropped.',
    result: '100%, 100%, 85%, and 100%: another circuit can take over.' },
  { name: 'Changing puzzles, recruiting', params: { strategy: 'recruit', seed: 6 },
    phases: CHANGING,
    about: 'Pruned to 8; from then on the worst circuit restarts with new random traits.',
    result: '100%, 80%, 85%, and 100%, with half the circuits. “5 steps ago” takes 1,400 steps '
      + 'the first time and 830 the second; 670 and 570 when all stay.' },
  { name: 'A puzzle comes back', params: { seed: 0 },
    phases: [phase('xor', 6000), phase('choose', 6000), phase('xor', 6000)],
    about: 'XOR, another puzzle, then XOR again, with 16 circuits.',
    result: '80% right in the first 200 steps back, against 64% for one circuit. Still no real memory '
      + 'of XOR: all circuits learn, so all forget.' },
]
