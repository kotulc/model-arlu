# Plan: the profile medium

Draft 2026-12-20 for discussion. It generalizes the [medium](../../docs/models/medium.md): every cell learns
a **profile**, its activity over the next H steps, from a template teacher signal, using per-step weights, a
ReLU threshold, and two training modes.

| Change vs today's medium | Today | Profile medium |
|---|---|---|
| Teacher | Next frame only (slot 1) | A template profile over slots 1..H |
| Weights per cell | W[d, e], shared by every rollout step | W[h, d, e], one 9 × 9 map per slot h |
| Nonlinearity | None (linear superposition) | ReLU with a learned threshold θ per cell and slot |
| Training | Online, on its own activity | Mode A (teacher-forced, parallel) or B (stepped, own messages) |
| Kept | 9 direction tags, frame gating, holding 1 per lit cell, delta rule, mode offsets B_m | |

## 1. Notation

| Symbol | Meaning |
|---|---|
| c, e, d | Cell; direction to a neighbor (9: 8 moves + stay); tag = the direction activity arrived from |
| x_t[c] | Frame at global step t (0..1) |
| h = 0..H | Slot: "h steps after t". Slot 0 = now |
| z_t[c, d, h] | The cell's profile: activity expected at c at t+h, tagged by arrival direction d. Total: z_t[c, h] |
| T_t[c, d, h] | Teacher profile (from future frames), same shape |
| W_c[h, d, e] | How much of c's slot-(h−1) activity tagged d is sent to neighbor c+e's slot h |
| θ_c[h] | ReLU threshold of cell c at slot h |
| r, m, δ | Template knobs: ramp length, dip length, dip depth |

## 2. The profile (teacher)

### Template

The template is set by an arrival offset j, where j = 0 is the step the ball arrives at the cell:

```
k(j) = 1 + j/r              for −r ≤ j ≤ 0      ramp: 0 at j = −r up to 1 on arrival
k(j) = −δ (m − j)/(m − 1)   for 1 ≤ j ≤ m      dip: −δ right after, back to 0 at j = m
k(j) = 0                    otherwise
```

A cell's teacher applies k to its own future frames: T_t[c, h] = template around each step the ball
occupies c. Two rules:
- **The positive part wins.** Take the strongest ramp or peak. The dip counts only where nothing is
  coming, so two balls and a dwelling ball don't cancel out.
- **Tagged teacher.** Each occupancy is tagged by which neighbor was lit one step earlier (its arrival
  direction), and the template runs per tag. Mode A needs this (section 5).

### Worked example

A ball moves right 1 px per step and is at x = 2 now. Knobs: r = 3, m = 3, δ = 0.5. Rows are cells and
columns are slots:

| Cell | h0 | h1 | h2 | h3 | h4 | h5 | h6 |
|---|---|---|---|---|---|---|---|
| x = 1 (behind) | −.50 | −.25 | 0 | 0 | 0 | 0 | 0 |
| x = 2 (ball) | **1** | −.50 | −.25 | 0 | 0 | 0 | 0 |
| x = 3 | .67 | **1** | −.50 | −.25 | 0 | 0 | 0 |
| x = 4 | .33 | .67 | **1** | −.50 | −.25 | 0 | 0 |
| x = 5 | 0 | .33 | .67 | **1** | −.50 | −.25 | 0 |
| x = 6 | 0 | 0 | .33 | .67 | **1** | −.50 | −.25 |

The table has two exact symmetries, and the design rests on them:

| Symmetry | Reading | Used for |
|---|---|---|
| **Down a column, shifted:** T[c, h] = T[c − e, h − 1] | A cell's profile is its upstream neighbor's, one slot later | Routing: what W[h] must learn |
| **Across global steps:** T_{t+1}[c, h] = T_t[c, h + 1] | Next step's profile is this one shifted left one slot (your reading b) | The wave: the profile slides as t advances |

### What the knobs mean

| Knob | Effect | Cost |
|---|---|---|
| r = 1 | No anticipation: the profile is the arrival spike alone | None |
| r > 1 | Dark cells ahead of the ball light up before it arrives (anticipation) | Needs the carry (section 3): the ramp lives in cells the frame says are dark |
| δ > 0 | Activity sent behind the ball is pushed down harder than "no ball" alone would | Too deep may make cells timid |
| m | How long "the ball just left" stays negative | Longer = stronger trail suppression |

## 3. One global step: the sweep

Information must travel one hop per slot: a ball h hops away can only reach a cell's slot h by h hops. So
a global step computes the profile **slot by slot**: a sweep of H sub-steps, each running in parallel
over all cells. This costs the same as today's forecast rollout, which already runs H steps every global
step.

```
slot 0    a = x_t · normalize(z_{t−1}[·, ·, 1] + ε)      lit cells: as today, hold 1, tags from the last forecast
          + g · (1 − x_t) · z_{t−1}[·, ·, 1]           dark cells: carry g of last step's forecast for now
slot h    in[c, e, h] = Σ_d z[c − e, d, h − 1] · W_{c−e}[h, d, e]     arriving from direction e
          u[c, h]     = Σ_e in[c, e, h]                                total arriving
          z[c, h]     = relu(u − θ_c[h])                               the threshold
          z[c, e, h]  = z[c, h] · in[c, e, h] / u                      tags keep their share
```

- **Carry g** is the wave in the model: slot 0 of dark cells is last step's forecast for now.
  - g = 0 is today's medium.
  - g > 0 is today's echo.
  - Ramps (r > 1) need g > 0.
  - Risk: the echo left trails before. The dip is what should keep them down now.
- **Forecast for horizon k** = the most activity at a cell over slots 1..k, so it scores exactly like
  today (near AUC, lean).
- **Control signal (joystick):** W[h] + B[m, h], the current mode held over all slots, as today.

## 4. The ReLU threshold

| Case | θ = 0 | θ = 0.6 |
|---|---|---|
| One stream arrives with 0.5 | 0.5 | **0** |
| Two streams, 0.5 each | 1.0 | **0.4** |
| One stream with 1.0 | 1.0 | 0.4 |

- **What it adds:** the output is no longer a sum, so two streams together can pass where one alone
  can't: an AND, the interaction the medium has lacked. θ = 0 is linear, as today.
- **How it learns:** the same delta step as the links. Lower θ when the cell is under its teacher,
  raise it when over: Δθ = −η · err while the cell is active. Start at θ = 0, never below 0.
- **What it will do in the first screen:** with one ball there is nothing to AND, so θ should only
  learn to cut weak spread and noise. Its AND role is tested at the paddle stage (ball meets paddle).
- **ReLU and the dip:** z ≥ 0, so the negative dip can't be produced, only taught. In the dip, err =
  T − z < 0 pushes every link that sent activity there downward, harder than a 0 target would. Depth δ
  sets how hard. That is the dip's whole job.

## 5. Learning (both modes)

The delta rule per slot, local: each link learns from the error at the cell it sends to. There is no
backprop across slots.

```
err[c, h]          = T[c, h] − z[c, h]
ΔW_s[h, d, e]      = η · a_s[d, h − 1] · err[s + e, h] · 1[u[s + e, h] > θ] / (|a_s|² + 1)
Δθ_c[h]            = −η · err[c, h] · 1[u[c, h] > θ]
```

Here a_s[·, h − 1] is the sender's tagged activity at slot h − 1. The two modes differ only in where that
comes from.

The teacher needs frames up to t + H + r − 1 (the ramp looks ahead) and m − 1 before t (the dip looks
back), so learning **lags** by L = H + r − 1 steps. A ring buffer keeps those frames (and for mode B, the
slot-0 states). The step learned at t is the one from t − L.

### Mode A: teacher-forced (fully parallel)

| Step | What happens | Parallel over |
|---|---|---|
| 1 | Take a stack of frames x_{t−1} .. x_{t+H+m} | |
| 2 | Build the tagged teacher T[c, d, h] for slots 0..H | cells, slots |
| 3 | Every slot at once: senders' activity = teacher **T⁺[·, ·, h − 1]**, then send, sum, ReLU | cells, slots, and many t at once |
| 4 | Error against T[h]; update W[h], θ[h] (mean over worlds) | |

- The medium is never run in training, only at test.
- **The carry is not teacher-forced.** By the wave symmetry, T_{t−1}[h + 1] = T_t[h] exactly, so a
  teacher-forced carry teaches the cell to copy itself and the routing learns nothing.
  - So A trains with g = 0 and turns the carry on only at test.
  - Ramps are therefore weaker in A; that is part of what the A vs B comparison shows.
- **The tags come from the frames** (true one-step arrival direction), not blended. Compare A with
  today's one-step tags (0.77 / +0.49), not the blended baseline.

### Mode B: stepped on its own messages (matches the test)

| Step | What happens | Parallel over |
|---|---|---|
| 1 | Observe x_t, run the sweep with current weights (section 3), push x_t and slot 0 into the buffer | cells |
| 2 | Take slot 0 stored at t − L; re-run its sweep with current weights | cells (slots one after another) |
| 3 | Build T_{t−L} from the buffered frames t − L .. t | cells, slots |
| 4 | Errors at every slot; update W[h], θ[h] (mean over worlds) | |

- B sees its own errors compound, as at test; tags can blend as today.
- Cost: H sub-steps per global step, about today's cost.

### Test (both modes)

Fresh clean episodes, learning off, free run with carry g. Scored by near AUC per horizon and lean, as
today. The teacher only scores.

## 6. First screen

Straight world, 3 000 steps, H = 8, seeds as today; winners then run on joystick. Each run should take
under a minute.

| Run | Principle tested | If yes | If no |
|---|---|---|---|
| 0. Today's medium, one-step and blended | Baseline: 0.77 / +0.49 and 0.79 / +0.68 | | |
| 1. B, r = 1, δ = 0, shared W, θ = 0 | Teaching every slot beats teaching the next frame alone | Profiles add information | The next frame was already enough |
| 2. Run 1 + per-slot W[h] | The H dimension buys something in a steady world | Keep W[h] | Shared W (ties go simpler); try W[h] again for speed (fast, brake) |
| 3. Best + dip δ ∈ {0.25, 0.5, 1}, m ∈ {2, 3} | The dip suppresses trails and raises lean | Keep the dip | Flat target |
| 4. Best + ramp r ∈ {2, 3}, carry g ∈ {0.5, 1} | Anticipation survives free running | Keep ramps | r = 1 |
| 5. Best + learned θ | The threshold doesn't hurt forecasts | Keep for the paddle stage | Check the noise floor, θ start |
| 6. Best in mode A | Teacher forcing carries over to free running | A for speed | B |

Ordering runs 1–4 by one knob at a time keeps each result readable. Joystick and the paddle come only
after a winner matches the baseline.

### Results (2026-12-20, first screen)

Straight world, training noise on, 3 000 steps, 4 seeds × 32 worlds. Scores are near AUC h8 / lean h4.
About 30 s per run. Files: `results/grid/horizon-*.json`.

| Run | Setting | Near h8 / lean h4 | Reading |
|---|---|---|---|
| 0 | Medium, one-step tags / blended (re-run) | 0.76 / +0.49, 0.77 / +0.65 | Baselines |
| 1 | B, shared W, r = 1 | 0.70 / +0.24 (blend 0.69 / +0.18) | Teaching every slot with one map hurts: the map compromises |
| 2 | + per-slot W[h] | 0.74 / +0.39, **blend 0.78 / +0.58** | Per-slot weights are needed once every slot is taught |
| 3 | + dip δ 0.25–1, m 2–3 | 0.65–0.74 / +0.37 to +0.50 | **Dip hurts**, even h1 (0.93 → 0.80): slow balls dwell, so the dip pulls "stay" links below their odds |
| 4 | + ramp r 2 / 3 / 4 / 6, carry 0 | 0.82 / 0.83 / 0.84 / 0.84, lean +0.69 to +0.74 | **Ramp helps**: estimates graded by time to arrival |
| 4 | ramp r 2 / 3 / 4 / 6, carry 0.5 | 0.82 / 0.84 / 0.85 / **0.86 / +0.76** | Carry adds 0.01–0.02 at 0.5; carry 1 smears (−0.03) |
| 5 | + threshold (θ rate 0.05) | **0.87 / +0.95** | Small θ (mean 0.01) cuts the weak spread behind the ball |
| 6 | Mode A (one-step tags), carry 0.5 / 0 / 0 + θ | 0.68 / +0.19, 0.72 / +0.39, 0.67 / +0.86 | **A fails** vs B at the same tags (0.82 / +0.60): its training inputs differ from the test |
| 7 | Joystick, best vs plain per-slot vs medium | 0.89 / +0.99, 0.89 / +1.00, 0.87 / +1.00 | Matches the medium; h4 0.95–0.96 all |

Best: `--per-slot --blend 0.75 --ramp 6 --carry 0.5 --threshold` (mode B).

## 7. Code

| Item | Plan |
|---|---|
| Script | `scripts/horizon.py` (new; `profile` is taken in `local.py`). Reuses `shift`, `back`, `blend`, and scoring from `scripts/medium.py` |
| Flags | `--mode {A,B}`, `--ramp r`, `--dip δ`, `--tail m`, `--carry g`, `--per-slot`, `--threshold`, `--signal` as today |
| Results | `results/grid/horizon-*.json` |
| Not now | Tests (design moving), docs and dashboard (after results), reward and global nodes beyond the mode signal |

## 8. Open points

1. **Carry vs trails.** Ramps need the carry and the carry was the echo that smeared. Does the dip fix it?
2. **Per-slot weights in steady worlds.** The column symmetry says every slot should learn the same
   routing. W[h] should pay off only where dynamics change with time-to-arrival (speed, gravity, braking).
3. **Mode A's tags** come from the frames, not blended: a possible gap between training and test.
4. **Dwelling balls** (speed < 1 px per step) blur the template's timing. The "positive part wins" rule
   is a first guess.
