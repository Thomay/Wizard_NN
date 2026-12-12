This is a university project from 2024 that I revisited recently.

# Wizard AI

A neural network, written from scratch in C, that learns to play the card game
[Wizard](https://en.wikipedia.org/wiki/Wizard_(card_game)) by playing against itself.

There is no public dataset of Wizard games, so the agent learns by self-play: copies of the current
agent play millions of rounds against each other, and two networks learn to predict the score that each
bid and each card leads to. Strength is measured with duplicate games, which replay the same cards
with every player in every seat, and every result comes with a confidence interval. Every hyperparameter
was chosen by a recorded experiment.

**Results** of the trained agent `models/wizard.bin` on 5,000 held-out test deals (95% confidence
intervals):

| `models/wizard.bin` seated with three… | heuristic agents | random agents | copies of itself |
|---|---|---|---|
| score per 15-round game | 340.2 ± 1.4 (they average 171) | 347.7 ± 1.3 (they average −351) | 445.9 ± 1.9 |
| duplicate gain (same cards, same seat) | **+188.9 ± 1.7** | +695.5 ± 2.1 | – |
| games won (25% = chance) | 74.5% | 100% | – |
| exact bids | 65.7% (heuristic: 51.6%) | 69.7% | 79.4% |

The *duplicate gain* is the agent's score minus what a heuristic agent scored in the same seat with the
same cards (see [Measuring strength](#measuring-strength)). The heuristic agent is a hand-written
player that beats random play by about 520 points per game.

- [Quick start](#quick-start)
- [The game](#the-game)
- [How the agent works](#how-the-agent-works)
- [Measuring strength](#measuring-strength)
- [A closer look at the trained agent](#a-closer-look-at-the-trained-agent)
- [How the hyperparameters were chosen](#how-the-hyperparameters-were-chosen)
- [Limits and next steps](#limits-and-next-steps)
- [Code map](#code-map)

## Quick start

Requires gcc with OpenMP, and Python 3 (standard library only) for the experiment scripts.

```sh
make                      # builds bin/ (train, evaluate, analyze, play) and the tests
make test                 # rules, features and neural-network tests
./bin/play                # play a game against three copies of the trained agent
./bin/evaluate --agent models/wizard.bin --opponent heuristic --per-round
./bin/train --out models/my_agent          # retrain with the chosen recipe (~30 min on 8 cores)
python3 scripts/analyze_model.py           # redo the measurements and figures of this README (~1 min)
```

`bin/evaluate` and `bin/play` accept an agent spec: `random`, `heuristic` or the path of a model file.
Every program prints its options with `--help`.

## The game

The engine (`src/game.c`) implements the official rules (Amigo / U.S. Games Systems) for 3 to 6 players:

- 60 cards: four suits numbered 1–13, four Wizards and four Jesters. Round *k* deals *k* cards to each
  player, so a 4-player game has 15 rounds. The deal moves one seat clockwise each round.
- The next card is turned up to set trump. A Jester means no trump. A Wizard lets the dealer choose
  the trump suit. In the last round, every card is dealt and there is no trump.
- Starting left of the dealer, each player bids the number of tricks they will win. Bids are public and
  may add up to anything.
- The player left of the dealer leads the first trick, and each trick's winner leads the next. You must
  follow the led suit if you can, but a Wizard or a Jester may always be played. After a Wizard lead,
  anything goes. After a Jester lead, the first non-Jester card sets the suit.
- A trick goes to the first Wizard, else the highest trump, else the highest card of the led suit. If
  only Jesters were played, the first Jester wins.
- An exact bid scores 20 + 10 per trick. A wrong bid costs 10 per trick of difference.

The tests (`tests/test_game.c`) check hand-built tricks for every rule above, invariants over thousands
of random games (legal moves, trick counts, scores), and the uniformity of the shuffle. An independent
check compared trick winners and legal moves with a separate implementation of the rules on 2M random
tricks.

## How the agent works

### Two networks, one score

Wizard has two kinds of decisions, so the agent has two multilayer perceptrons. Each predicts the
**expected score of the round** for every possible action, and the agent picks the legal action with
the highest prediction.

| Network | Inputs: what the acting player can see | Outputs |
|---|---|---|
| Bidding, `117 → 128 → 128 → 21` | own hand, trump, turned-up card, round size, seat, bids already made | expected round score of each bid 0–20 |
| Card play, `426 → 256 → 256 → 256 → 54` | own hand, cards already played, cards on the table, bids and tricks of every player, suits each opponent is known to lack, which of its cards are legal, would win the trick now, or are sure to win it | expected round score of playing each card |

Hidden layers use ReLU and the output layer is linear. Weights use He initialisation and are trained
with Adam. When a Wizard is turned up and the agent deals, it names its strongest suit as trump (a
fixed rule, not learned).

The inputs are 0/1 flags and small counts. A set of cards takes 60 inputs: one per suit card, plus a
"how many" thermometer for the Wizards and one for the Jesters, since cards of each kind are
interchangeable.

**Canonical suits.** Suits only matter through their role in the round, so the inputs use suit
*slots* instead of colours. Slot 0 is trump, the next slot is the led suit, and the other suits follow,
longest in hand first, ties broken by colour. The network then learns "a high trump wins" once instead
of four times. A test checks that relabelling the suits of a game state leaves the inputs unchanged
whenever no tie had to be broken.

### Self-play instead of a dataset

The agent generates its own data with **Deep Monte Carlo** learning, the method behind DouZero (Zha et
al., ICML 2021). DouZero is a strong agent for the card game Dou Dizhu, which shares Wizard's
difficulties: hidden cards, several players, and a reward only at the end of a deal. The training loop
(`src/train.c`):

1. Four copies of the current agent play 256 rounds, with round sizes drawn uniformly as in a real game.
   With probability ε = 0.1 an action is chosen at random (exploration). Every decision that had a
   choice is logged with what the player saw.
2. At the end of each round, every logged decision is labelled with the final score of the player who
   made it, scaled by 0.01. The networks regress their prediction for the chosen action onto that score
   (mean squared error): one pass over the new decisions, in mini-batches of 256 card plays and
   64 bids.
3. Repeat for 10 million rounds. The learning rate (3·10⁻⁴) decays linearly to a tenth of its value.
   Every 500,000 rounds the greedy agent (ε = 0) is evaluated against the heuristic agent, and a
   checkpoint is saved.

The target is the actual outcome of the round, not a bootstrapped estimate. This avoids the
instabilities of Q-learning with function approximation, at the cost of noisier targets, which the
large number of rounds averages out.

Training is deterministic: the same seed gives the same model whatever the number of threads. It runs
in parallel, with OpenMP for both the self-play games and the mini-batch gradient, at about 5,000
rounds per second on 8 cores, so the final model takes about 30 minutes.

![Training curves of the final recipe](experiments/figures/final.svg)

The two training seeds end within one point of each other. Most of the gain comes in the first two
million rounds, but the curve still rises at the end.

## Measuring strength

Luck of the deal dominates single games: a game score varies by more than a hundred points from one
deal to the next. `bin/evaluate` therefore uses **duplicate games**, the trick of bridge tournaments.

- Each sequence of deals is played once with the opponent agent in every seat. This is the reference
  game.
- It is then played once more for each seat, with the candidate in that seat and the opponent in the
  others.
- The **duplicate gain** is the candidate's score minus the reference score of the same seat. The
  cards were the same; only the decisions changed.

Standard errors are computed over independent deal sequences. All numbers here use 5,000 sequences
(25,000 games), which gives intervals of about ±2 points per game.

**Three sets of deals.** The evaluations made during training use their own deals. The comparisons
between trained models, which chose every hyperparameter, use separate validation deals. The numbers in
this README use a third set of test deals, which played no part in any choice.

**Baselines** (`src/agents.c`):

- `random` plays uniformly random legal moves.
- `heuristic` bids the sum of hand-tuned per-card chances of winning a trick. It then plays to hit its
  bid: it wins with its cheapest sure winner while it still needs tricks, and dumps its highest losing
  card once it has enough.

## A closer look at the trained agent

These measurements come from `bin/analyze`, which replays the test games of the results table and
records every round. The agent sits in every seat, and each round is compared with what the heuristic
agent did in the same seat with the same cards. `python3 scripts/analyze_model.py` regenerates every
figure and table below. The numbers behind each figure are in
[`experiments/analysis/`](experiments/analysis).

### Where the points come from

![Mean score per round by round size](experiments/figures/per_round_score.svg)

The gain over the heuristic grows with the number of cards: +2.0 points per round with 1 card, +8.3
with 5, +12.9 with 10, and +17.9 with 14. Larger hands leave more room for planning.

The last round stands out, at **+44.4**. All 60 cards are dealt and there is no trump. The heuristic
loses points on average in that round (−6.9), while the agent scores 37.5, its best round. The
heuristic's per-card trick chances were tuned for rounds with a trump suit and a partial deal, which
this round is not. The agent learned it like any other round.
([per_round.csv](experiments/analysis/per_round.csv))

### Bidding accuracy

![Exact bids by round size](experiments/figures/per_round_exact.svg)

The agent makes its bid exactly in 65.7% of rounds, against 51.6% for the heuristic. It is more
accurate at every round size. The gap widens from 5 points with 1 card to 15 points with 14 cards,
and reaches 35 points in the last round.

![Distribution of tricks won minus tricks bid](experiments/figures/bid_error.svg)

The two agents miss in opposite directions:

- **Heuristic:** it won more tricks than it bid in 32% of rounds, and fewer in 16%. Its misses are
  mostly tricks it did not want but could not avoid.
- **Agent:** its misses are mostly one trick short: 22% of rounds at −1, against 8% at +1. Falling one
  short costs 10 points, like going one over, so this lopsidedness is not a weakness in itself. The
  next figure shows where it comes from.

([bid_error.csv](experiments/analysis/bid_error.csv))

### Does the network know what its bid is worth?

The bidding network's output for the chosen bid is a prediction of the round score. Grouping rounds by
that prediction and comparing it with the score actually obtained measures its calibration.

![Calibration of the bidding network](experiments/figures/calibration.svg)

| Table | Mean prediction | Mean actual score | Bias |
|---|---|---|---|
| with 3 heuristic agents | 27.1 | 22.7 | over-confident by 4.4 points per round |
| with 3 copies of itself | 27.4 | 29.8 | cautious by 2.4 points per round |

At both tables the actual score rises steadily with the prediction, so the network ranks situations
well. The level of its predictions is off, though, and both biases trace back to how it was trained.

- **With copies of itself, it is cautious.** It learned its values from games in which every player,
  itself included, made 10% random moves. Without those moves the rounds go better than it predicts.
- **With heuristic agents, it is over-confident.** It never met them during training. Heuristic agents
  take tricks they did not bid for (previous figure), which can break the plans the agent bid on.

([calibration.csv](experiments/analysis/calibration.csv),
[calibration_by_round.csv](experiments/analysis/calibration_by_round.csv))

### Bidding position

![Gain by bidding position](experiments/figures/position.svg)

The agent gains in every seat, and most as the dealer: +14.0 points per round, against +11.8 as the
first bidder. The dealer bids last and sees every other bid, so the agent makes better use of that
information than the heuristic does.
([position.csv](experiments/analysis/position.csv))

### Other table sizes

![Gain at other table sizes](experiments/figures/table_sizes.svg)

| Players | Rounds | Duplicate gain per game | Win rate (chance) | Exact bids (heuristic) |
|---|---|---|---|---|
| 3 | 20 | +258.7 ± 2.7 | 82.5% (33%) | 49.4% (37.0%) |
| 4 | 15 | +188.9 ± 1.7 | 74.5% (25%) | 65.7% (51.6%) |
| 5 | 12 | −10.0 ± 1.3 | 15.1% (20%) | 47.9% (56.6%) |
| 6 | 10 | −42.0 ± 1.0 | 6.4% (17%) | 46.5% (59.1%) |

The model was trained at 4-player tables only. It carries over to 3 players, but at 5 and 6 players it
bids worse than the heuristic and loses to it. Its inputs for a fifth and sixth player were always
empty during training, and its sense of how many tricks a hand wins was learned with 4 hands at the
table. The training program supports every table size (`bin/train --players 5`), so the fix is to
train one model per table size.
([table_sizes.csv](experiments/analysis/table_sizes.csv))

## How the hyperparameters were chosen

`scripts/sweep.py` trains competing configurations and scores each one on the validation deals. It also
trains repeated seeds of one configuration to measure the noise between training runs (about 6 to 15
points per game at 2M rounds), so that differences smaller than this noise count as ties. The four
stages, 34 runs in total, are detailed with their figures in
[`experiments/README.md`](experiments/README.md):

| Question | Finding | Choice |
|---|---|---|
| Learning-rate schedule | Linear decay to 10% beats a constant rate by about 24 points per game | decay to 0.1× |
| Exploration | ε must stay on for the whole run: lowering it to 0.01 costs 25–45 points, and 0.1 beat 0.05 and 0.2 (one seed each, consistent trend) | ε = 0.1 for bids and cards |
| Network shape | Three hidden layers of 256 beat two at any width; 3 × 384, 4 × 256 and a deeper bidding network land within the seed noise | 256-256-256 |
| Learning rate | 3·10⁻⁴ beats 10⁻³; 10⁻⁴ learns too slowly | 3·10⁻⁴ |
| Activation | ReLU beats tanh by 24 points, and is faster | ReLU |
| Batch size, data reuse, learning frequency, weight averaging | None beats the defaults | the defaults |
| Training length | 10M rounds beats 2M by +24 points head to head | 10M rounds |

## Limits and next steps

- **One table size.** See [Other table sizes](#other-table-sizes): train one model per table size.
- **Trained only against itself.** The calibration shows that it misjudges opponents it never met.
  Mixing past snapshots and the heuristic agent into the training tables would expose it to more styles
  of play.
- **Trump choice is not learned.** When a Wizard is turned up, the dealing agent names its strongest
  suit by a fixed rule.
- **Selfish play.** The agent maximises its own score. It never tries to make an opponent miss a bid,
  which matters when competing for first place.
- **Ideas for more strength:** more inputs (for example the number of unseen higher cards in each
  suit), bootstrapped targets such as TD(λ) to reduce noise, and Boltzmann instead of ε-greedy
  exploration.

## Code map

| File | Role |
|---|---|
| `src/cards.[ch]` | Card ids (0–59) and card sets as 64-bit masks |
| `src/game.[ch]` | Rules engine: dealing, trump, bidding, legal moves, trick winner, scoring, the view of one player |
| `src/rng.h` | Seedable xoshiro256** generator; every random draw goes through an explicit generator |
| `src/nn.[ch]` | Multilayer perceptron: He initialisation, ReLU/tanh, linear output, single-sample and mini-batch backpropagation (OpenMP), Adam, save/load |
| `src/encoding.[ch]` | Game view → network inputs, canonical suit slots, card ↔ action mapping |
| `src/agents.[ch]` | Agent interface; random, heuristic and neural agents; model files |
| `src/arena.[ch]` | Playing rounds and full games; duplicate evaluation and its statistics |
| `src/train.c` | Self-play training (Deep Monte Carlo) |
| `src/evaluate.c` | Duplicate evaluation of an agent against another, from the command line |
| `src/analyze.c` | Per-round records of a trained agent, with its bidding network's predictions |
| `src/play.c` | Play against the agents in the terminal |
| `tests/` | Rules (hand-built tricks, random-game invariants, shuffle uniformity, suit-relabelling invariance of the inputs), gradient checks and batched/serial gradient agreement |
| `scripts/sweep.py` | Hyperparameter sweeps ([`experiments/README.md`](experiments/README.md)) |
| `scripts/analyze_model.py` | Measurements and figures of [A closer look at the trained agent](#a-closer-look-at-the-trained-agent) |
| `scripts/crosstable.py`, `scripts/plot_curves.py`, `scripts/svgchart.py` | Head-to-head tables, learning curves and the SVG chart helpers (standard library only) |
