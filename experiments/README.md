# Experiments

Every design choice of the training procedure was settled by an experiment. This file records them.
The raw data sits in `runs/<stage>/`: each training's CSV log (one evaluation every 100,000 rounds),
its console log, and `results.csv` for the stage. Rerun any stage with
`python3 scripts/sweep.py <stage>`. Runs are deterministic: the same seed and configuration give the
same model, whatever the number of threads.

## Protocol

- **Budget.** Each configuration trains for 2,000,000 self-play rounds of 4 players (about 6–10 minutes
  with 8 threads; two trainings run side by side).
- **Score.** The final model is evaluated against the heuristic agent on **2,000 fresh deals**, a seed
  never seen during training. Each deal gives 5 games (10,000 games in total), and the metric is the
  **duplicate gain**: the agent's score minus the heuristic's score in the same seat with the same cards,
  in points per 15-round game. Intervals are 95% confidence intervals over deals.
- **Noise.** Two sources of noise matter. The first is evaluation noise: ±2.7 points with 2,000 deals.
  The second is run-to-run variation from the training seed; stage `arch` measures it with three seeds
  of the same configuration. Treat differences below roughly two run-to-run standard deviations as
  ties.
- **Base configuration.** Each stage starts from the best configuration so far (`BASE` in
  `scripts/sweep.py`) and changes one aspect.

## Stage 1 – schedules (`schedule`)

**Question.** Should the learning rate stay constant or decay? How much exploration should self-play
use? Base: 2 × 256 card-play network, Adam with learning rate 3e-4.

![Learning-rate and exploration schedules](figures/schedule.svg)

| learning rate | exploration ε | duplicate gain | win rate | exact bids |
|---|---|---|---|---|
| **decays linearly to 10%** | **0.05 throughout** | **+153.9 ± 2.7** | **67.5%** | **63.4%** |
| constant | 0.05 throughout | +129.4 ± 2.6 | 59.4% | 60.0% |
| decays to 10% | 0.1 decaying to 0.01 | +126.3 ± 2.7 | 58.3% | 60.5% |
| constant | 0.1 decaying to 0.01 | +123.6 ± 2.7 | 57.9% | 59.8% |
| decays to 10% | 0.01 throughout | +108.8 ± 2.8 | 52.8% | 58.1% |
| constant | 0.01 throughout | +103.3 ± 2.7 | 50.2% | 57.6% |

**Findings.**
- With a constant learning rate, the agent stops improving after about 400,000 rounds. The policy
  oscillates by ±15 points between evaluations, because the updates keep reacting to noisy
  Monte-Carlo returns. Decaying the rate keeps it improving until the end: +24 points.
- Exploration must stay on. Every schedule that ends at ε = 0.01 loses 25–45 points. An action's
  predicted score is only corrected when the action is tried. With little exploration, wrong estimates
  for rarely chosen cards never get fixed, and the greedy policy is built on them.

**Adopted:** linear learning-rate decay to 10%, constant ε = 0.05. This stage ran before a review fix
that clamps one input feature (tricks still needed per trick left) to [−1, 1]. Its base configuration,
rerun after the fix as `arch/h256x256_lr3e-4`, scored +152.8 against +153.9.

## Stage 2 – network size and learning rate (`arch`)

![Card-play network shape](figures/arch_shapes.svg)

| card-play network | lr 1e-4 | lr 3e-4 | lr 1e-3 |
|---|---|---|---|
| 2 × 128 | | +144.0 | +104.5 |
| 2 × 256 | +141.8 | +152.8 (seeds 2, 3: +146.6, +158.5) | +146.9 |
| 2 × 512 | | +151.7 | +146.5 |
| **3 × 256** | | **+175.9** | +155.4 |

Each cell gives the duplicate gain against the heuristic (± 2.7 for each cell).

**Findings.**
- **Run-to-run noise.** Three seeds of the same configuration give +152.8, +146.6 and +158.5, a
  standard deviation of about 6 points. Differences of less than about 12 points between single runs
  mean little.
- **Learning rate.** 3e-4 is best at every size. 1e-3 is worse everywhere, badly so for the small
  network. 1e-4 learns too slowly for this budget.
- **Width.** 128 units are slightly worse than 256, and 512 adds nothing at this budget while costing
  2.4× the training time.
- **Depth.** A third hidden layer gives the best result: +175.9.

**Adopted:** card-play network 3 × 256, learning rate 3e-4.

## Stage 3 – depth, checked (`depth`)

A single good run of the 3-layer network could be luck, so stage 3 adds two seeds and tries going
further.

| variant (otherwise 3 × 256) | duplicate gain | win rate | exact bids | training time |
|---|---|---|---|---|
| 3 × 256, seed 1 (stage 2) | +175.9 ± 2.7 | 73.7% | 65.5% | 410 s |
| 3 × 256, seed 2 | +173.3 ± 2.6 | 73.3% | 65.3% | 391 s |
| 3 × 256, seed 3 | +147.9 ± 2.6 | 66.1% | 62.6% | 405 s |
| 3 × 384 | +177.2 ± 2.7 | 71.8% | 65.5% | 624 s |
| 4 × 256 | +159.3 ± 2.8 | 69.0% | 63.8% | 523 s |
| bidding network 3 × 128 instead of 2 × 128 | +163.4 ± 2.6 | 69.5% | 64.2% | 304 s |

**Findings.**
- Over three seeds each, the 3-layer network averages +165.7 against +152.6 for two layers. The
  3-layer seeds vary more, with a standard deviation of about 15. Two of its three seeds beat every
  2-layer run. The gain is likely real but uncertain in size.
- Wider (3 × 384), deeper (4 × 256) and a deeper bidding network all land inside the spread of the
  3 × 256 seeds. None is clearly better, and all cost more.
- The spread between seeds is now as large as most effects being measured. This is why stage 4 tests
  averaging the weights, and why the final model is chosen among two seeds on separate validation
  deals.

**Adopted:** 3 × 256 card-play network, 2 × 128 bidding network.

## Stage 4 – data use, activation, exploration (`data`)

Each run changes one setting of the 3 × 256 configuration. For comparison, that configuration scored
+175.9, +173.3 and +147.9 over three seeds (mean +165.7).

| change | duplicate gain | win rate | exact bids | training time |
|---|---|---|---|---|
| **ε = 0.1 (instead of 0.05)** | **+180.5 ± 2.6** | **74.0%** | **66.5%** | 451 s |
| ε = 0.2 | +171.1 ± 2.7 | 74.1% | 65.8% | 444 s |
| learning rate decays to 1% instead of 10% | +168.9 ± 2.6 | 71.4% | 64.6% | 423 s |
| evaluate an exponential moving average of the weights (decay 0.9999) | +168.9 ± 2.7 | 72.1% | 64.8% | 441 s |
| bidding network 2 × 256 | +164.0 ± 2.7 | 69.3% | 64.3% | 550 s |
| minibatch 128 (instead of 256) | +158.4 ± 2.7 | 68.2% | 64.3% | 436 s |
| learn every 64 rounds (instead of 256) | +158.3 ± 2.7 | 66.9% | 63.7% | 826 s |
| minibatch 1024 | +150.6 ± 2.7 | 65.1% | 63.1% | 609 s |
| learn every 1024 rounds | +150.1 ± 2.7 | 66.1% | 62.8% | 556 s |
| 2 passes over each batch of data | +145.7 ± 2.7 | 65.0% | 63.1% | 675 s |
| tanh instead of ReLU | +141.3 ± 2.6 | 60.0% | 62.4% | 978 s |

(Training times vary with what ran alongside, and tanh is also slower to compute.)

**Findings.**
- **Activation.** tanh is clearly worse than ReLU (−24 points against the seed mean) and slower. ReLU
  in the hidden layers, with a linear output layer, is the right choice.
- **Data use.** Reusing data (2 passes), larger minibatches and rarer learning phases all land at the
  low end of the seed range, and none of the alternatives beats the defaults (minibatch 256, learning
  after every 256 rounds, one pass).
- **Exploration.** ε = 0.1 gives the best single run of the whole study. With stage 1 (0.01 ≪ 0.05),
  it shows a consistent trend: exploration is the most important hyperparameter after the
  learning-rate schedule. ε = 0.2 starts to cost points again. One seed cannot separate 0.1 from 0.05
  with certainty, but the trend supports 0.1.
- **Weight averaging and a lower final learning rate** sit at the seed mean: no measurable gain. Both
  remain available as options (`--weight-avg`, `--lr-end`).

**Adopted:** ε = 0.1 for bids and card play. These choices are now the defaults of `bin/train`.

## Final model (`final`)

The adopted configuration was trained 5× longer, for 10 million rounds, with two seeds:
`python3 scripts/sweep.py final --rounds 10000000`. Each run took about 32 minutes with 8 threads.

![Final training](figures/final.svg)

**Model selection without bias.** Seed 1 was designated in advance as the shipped model
(`models/wizard.bin`). Both models were scored on the usual validation deals (seed 4242), then on
**5,000 test deals that nothing had seen** (seed 20261210, 25,000 games).

| model | validation (2,000 deals) | test (5,000 deals) | win rate (test) | exact bids (test) |
|---|---|---|---|---|
| seed 1 = `models/wizard.bin` | +188.2 ± 2.7 | **+188.9 ± 1.7** | 74.5% | 65.7% |
| seed 2 | +188.6 ± 2.7 | +189.7 ± 1.7 | 75.0% | 66.3% |

The longer budget removed most of the run-to-run variation seen at 2M rounds: the two seeds agree
within 1 point.

**Does training longer keep helping?** Against the heuristic, the gain slows down after 2M rounds
(+180 → +189), because that metric saturates. Head-to-head games show the improvement more clearly.
Each cell is the duplicate gain of the row agent seated with three copies of the column agent (2,000
deals, seed 9001, `python3 scripts/crosstable.py ...`):

| agent \ opponents | final (10M rounds) | same run at 2M | 2M-round training | heuristic | random |
|---|---|---|---|---|---|
| final (10M rounds) | – | +39.4 ± 2.3 | +24.2 ± 2.2 | +188.7 ± 2.6 | +696.0 ± 3.3 |
| same run at 2M | −46.7 ± 2.2 | – | −20.6 ± 2.1 | +168.2 ± 2.7 | +654.4 ± 3.3 |
| 2M-round training (stage 4, ε = 0.1) | −25.8 ± 2.1 | +19.5 ± 2.2 | – | +180.6 ± 2.5 | +673.9 ± 3.2 |
| heuristic | −213.1 ± 2.6 | −181.7 ± 2.8 | −208.5 ± 2.6 | – | +560.3 ± 3.2 |
| random | −796.3 ± 3.2 | −746.0 ± 3.2 | −764.2 ± 3.2 | −520.7 ± 3.2 | – |

The ordering is the same in every column: final > 2M-round training > the final run's own 2M snapshot
> heuristic > random. The 2M snapshot of the 10M run is weaker than a full 2M-round training because
its learning rate had not decayed yet.

## Summary of the recipe

| setting | value | evidence |
|---|---|---|
| card-play network | 426 → 256 → 256 → 256 → 54, ReLU, linear output | stages 2–3; tanh −24 (stage 4) |
| bidding network | 117 → 128 → 128 → 21 | larger variants tie (stages 3–4) |
| optimizer | Adam, lr 3e-4, decaying linearly to 3e-5 | stage 1 (+24 vs constant), stage 2 |
| exploration | ε = 0.1, constant, for bids and cards | stage 1 (0.01 ≪ 0.05), stage 4 (0.1 best) |
| data | learn after every 256 rounds, minibatch 256, one pass | stage 4 (alternatives tie or lose) |
| budget | 10M rounds | final stage (+24 head-to-head vs 2M) |
