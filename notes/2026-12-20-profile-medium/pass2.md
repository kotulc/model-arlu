# Pass 2: layers, harder worlds, control and reward

Autonomous pass, 2026-12-20. Quick checks: 600 steps at rate 20 (~10 s), dynamics check per slot (fidelity,
center vs truth); full runs only for winners. Code: `scripts/horizon.py` (medium), `scripts/agent.py`
(acting). Results: `results/grid/q-*.json`, `results/grid/agent-*.json`.

## Lessons

| # | Lesson | Evidence |
|---|---|---|
| 1 | **Independent layers can't learn depth**: a deep slot's input stays blurred until earlier slots learn | Snapped balls: own weights per slot, slot-8 fidelity 0.23, straight-on 0.15 (uniform) |
| 2 | **Learn the dynamics once at slot 1, share it down; deeper layers learn offsets** (`--layers base`) | Snapped: slot-8 fidelity 0.86; straight with ramp: centers 5.5 vs truth 5.8 |
| 3 | The ramp is what moves deep layers forward | No ramp: centers stall at 1.2–1.6 px whatever the slot |
| 4 | End-to-end gradients through the slots (Adam) fail: sparse targets push activity to 0 | Near h8 0.59–0.71, fidelity 0 at rate 0.05 |
| 5 | **Speed needs a wider neighborhood**: a tag = the arrival offset within the reach | Fast world, reach 2: near h8 0.68 → 0.78, slot-8 center 4.5 → 8.1 (truth 10) |
| 6 | Reversals and braking are hedged, not forecast (center stays on the ball) | Brake, reverse: center ≈ 0 at every reach |
| 7 | **Control offsets learn ownership**: where actions change the dynamics | Paddle: offsets 1.00 on the bottom row, ≤ 0.05 elsewhere; joystick: everywhere |
| 8 | A learned threshold is unstable with persistent objects; it erased the ball's deep forecast | Paddle: θ mean 0.65, slot-8 activity 0.01 |
| 9 | **Every cell needs a resource bound**, dark ones too | Carry without a cap: activity 10^20 in 50 steps of play |
| 10 | **Persistent objects need conservation** (links pass on all activity) | Paddle mass through 8 slots: 3.3 → 0.2 without, 3.2 → 2.3–2.9 with |
| 11 | Reward needs **separate streams**: tags mix self and world in one channel | Known own/world split: 0.82 catch; one-stream readouts (linear, tag pairs, co-occurrence, shared): 0.08–0.20 |
| 12 | **Self = cells where control matters** (crisp); the world rolls out **without** control | Learned own map = bottom row exactly; contact plan 0.87–0.90 (world under the plan: 0.56) |
| 13 | **Reward learns on self-world co-activity** (own × world, …), one weight set for all slots | Plan from learned reward: 0.43 (600 steps), 0.56 (1500), **0.70** (3000); random 0.17 |
| 14 | Normalized delta steps must not be summed over slots | Summing 8 slots = rate 4: weights diverge |
| 14b | **Layers' role**: one map iterated (tied, taught at slot 1) suffices for steady dynamics; per-layer offsets correct the errors that compound with depth where the map is imperfect | Straight, bounce: tied 0.77 / 0.76 vs base 0.75; fast (reach 2): tied 0.71 / +0.33, center 6.4 vs base 0.78 / +0.71, 8.1 (truth 10) |
| 15 | **Dynamics links need the delta rule, not co-occurrence**: only the error explains away shared credit | Snapped: straight-on 0.77 vs 0.39, slot-8 fidelity 0.71 vs 0.20 |
| 16 | **Agency, per activity**: ownership travels with the activity and is earned where the controlled forecast beats the control-free one (error contrast, not raw error) | Paddle: bottom row 0.99 own within 7 steps, ball ≤ 0.02; raw-error evidence: 0.76 after 40 steps |
| 17 | Carry the soft share, cut it crisp only for use | Crisp carry: a 0.3 nudge rounds back to 0 forever |
| 18 | **Objects are contiguous**: touching lit cells share ownership, but only where own activity arrived | Without grouping: paddle edges stay world, contact 0.27; plain grouping merges the landing ball, 0.54; restricted: 0.65 |
| 19 | **Ownership travels with all activity**, dark carried activity included | Lit only: the paddle's carried ghost sits in the world stream, contact 0.64; all: **0.90** (= cell map) |
| 20 | Planning needs **random tie-breaking** (babbling while nothing is known) | Argmax ties always picked "stop": no movement, no agency evidence |
| 21 | **The control-free baseline is the dynamics expected over actions** (mean of the mode offsets), not the base links | Base links: goal looked controlled under moves 25% of steps; mean over modes: 10–17%, ball 72–81% |
| 22 | Agency evidence accumulates slowly and three-way (clear yes, clear no, no update) | A static goal fits the "stop" action; only a slow average across actions separates it |
| 23 | **Open: identity where self and world touch** | Reach: grouping merges the goal into self (contact ≈ random); without grouping 2.70 goals / 100 steps vs random 0.58, expert 18.9; paddle needs grouping (0.88 vs 0.40) |
| 24 | Same template, opposite goal: the loss node learns contact and the plan avoids it | Dodge: hit by 1 % of balls vs 17 % random, 10 % expert |

## Where the general template stands

| Part | Mechanism | State |
|---|---|---|
| Dynamics | Profile medium, base + per-slot offsets, ramp teacher, carry with a cap, conservation for persistent objects | Works on ball worlds; speed via reach |
| Control | Mode offsets on the links | Learns what actions do and where |
| Self | Agency per activity: carried with all activity; earned where the actual mode's forecast beats the one expected over modes; touching lit cells grouped | Paddle body 0.99–1.00, ball ≤ 0.01; roaming body vs goal: open |
| Reward | Gain / loss nodes on self-world co-activity, template teacher, normalized delta | Full runs (3000 steps): paddle **0.71** catches (contact 0.94, random 0.18); dodge **0 %** hits (random 18 %, expert 10 %); reach 8×8 **1.95** goals / 100 steps (contact 3.72, random 0.50, expert 18.9) |
| Acting | Roll self under each plan, world under the action-averaged dynamics; best predicted reward, random ties | No TD, no replay |

## Learning rules by role

| Role | Rule that worked | Tried and failed |
|---|---|---|
| Dynamics links (competing inputs) | Normalized delta (local error at the receiving cell) | Co-occurrence (no explaining away), end-to-end gradient (collapses to silence) |
| Depth (slots) | One map at slot 1, tied or + per-slot offsets for imperfect maps | Own weights per slot (deep inputs blurred), shared map taught at every slot |
| Control | Mode offsets, same delta rule | — |
| Reward (sparse global signal) | Normalized delta on few global co-activity features | Per-cell readouts (too little data per cell), co-occurrence averages, ReLU readouts (die) |
| Self | Evidence accumulation (contrast vs action-averaged forecast), carried with activity | Raw error evidence (too slow), crisp carry (never accumulates), sharpened carry (unstable) |

## Open

- Identity where self and world objects touch (reach): adjacency and arrival don't separate them.
- Contact gain also predicts loss (near misses): finer co-activity features (per tag, per slot) may separate them.
- Learned-reward plans trail the hand-built contact score (0.70 vs 0.90 on the paddle).
- Conservation vs threshold: which bound applies to which object.
