#!/usr/bin/env python3
"""Measures a trained agent in detail and draws the figures of the README.

usage: python3 scripts/analyze_model.py [--model models/wizard.bin] [--deals 5000] [--seed 20261210]

Runs bin/analyze (duplicate games against the heuristic agent, the same games as
bin/evaluate with the same seed) and bin/evaluate at other table sizes, then
writes summary tables to experiments/analysis/ and SVG figures to
experiments/figures/. Uses the Python standard library only.
"""
import argparse
import csv
import math
import os
import subprocess
from collections import defaultdict

from svgchart import column_chart, line_chart

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGENT, OPP = "Neural agent", "Heuristic agent"


def mean_se(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n) if n > 1 else 0.0


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def analyze_rows(model, opponent, deals, seed):
    """Streams the per-round records of bin/analyze."""
    proc = subprocess.Popen([os.path.join(ROOT, "bin", "analyze"), "--agent", model, "--opponent", opponent,
                             "--deals", str(deals), "--seed", seed], stdout=subprocess.PIPE, text=True)
    yield from csv.DictReader(proc.stdout)
    if proc.wait() != 0:
        raise SystemExit("bin/analyze failed (run `make` first)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/wizard.bin")
    p.add_argument("--deals", type=int, default=5000)
    p.add_argument("--seed", default="20261210", help="the test seed, never used to train or select")
    p.add_argument("--tables", default="3,4,5,6", help="table sizes for the generalisation figure")
    a = p.parse_args()
    data_dir, fig_dir = os.path.join(ROOT, "experiments", "analysis"), os.path.join(ROOT, "experiments", "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    seed_note = f"{a.deals:,} test deals, candidate in every seat"

    # Aggregate the per-round records on the fly (deal-level sums give standard errors over deals).
    by_round = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))  # k -> deal -> [gain, n, exact, exact_opp]
    score_k = defaultdict(lambda: [0, 0, 0])  # k -> [score, opp score, count]
    by_pos = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # position -> deal -> [gain, n]
    errors = defaultdict(lambda: [0, 0])  # tricks - bid -> [agent count, opponent count]
    calib = defaultdict(lambda: [0.0, 0.0, 0])  # predicted bin -> [predicted, actual, count]
    calib_k = defaultdict(lambda: [0.0, 0.0, 0])  # round size -> [predicted, actual, count]
    rows = 0
    for r in analyze_rows(a.model, "heuristic", a.deals, a.seed):
        d, k, pos = int(r["deal"]), int(r["round"]), int(r["position"])
        s, so = int(r["score"]), int(r["opp_score"])
        exact, exact_opp = r["bid"] == r["tricks"], r["opp_bid"] == r["opp_tricks"]
        cell = by_round[k][d]
        cell[0] += s - so
        cell[1] += 1
        cell[2] += exact
        cell[3] += exact_opp
        sk = score_k[k]
        sk[0] += s
        sk[1] += so
        sk[2] += 1
        pc = by_pos[pos][d]
        pc[0] += s - so
        pc[1] += 1
        errors[max(-3, min(3, int(r["tricks"]) - int(r["bid"])))][0] += 1
        errors[max(-3, min(3, int(r["opp_tricks"]) - int(r["opp_bid"])))][1] += 1
        v = float(r["predicted"])
        c = calib[math.floor(v / 10)]
        c[0] += v
        c[1] += s
        c[2] += 1
        c = calib_k[k]
        c[0] += v
        c[1] += s
        c[2] += 1
        rows += 1

    # 1. Score and exact bids per round size.
    ks = sorted(by_round)
    table = []
    for k in ks:
        cells = by_round[k].values()
        gain, gain_se = mean_se([c[0] / c[1] for c in cells])
        n = sum(c[1] for c in cells)
        sk = score_k[k]
        table.append([k, sk[0] / sk[2], sk[1] / sk[2], gain, 1.96 * gain_se,
                      sum(c[2] for c in cells) / n, sum(c[3] for c in cells) / n])
    write_csv(os.path.join(data_dir, "per_round.csv"),
              ["cards", "score", "opp_score", "gain", "gain_ci95", "exact", "opp_exact"],
              [[k, f"{s:.2f}", f"{so:.2f}", f"{g:.2f}", f"{ci:.2f}", f"{e:.4f}", f"{eo:.4f}"]
               for k, s, so, g, ci, e, eo in table])
    line_chart(os.path.join(fig_dir, "per_round_score.svg"), "Mean score per round, by round size",
               f"Same cards, same seat; {seed_note}", "cards dealt to each player (round of the game)",
               "points per round", [(AGENT, ks, [t[1] for t in table], None),
                                    (OPP, ks, [t[2] for t in table], None)], x_ticks=ks)
    line_chart(os.path.join(fig_dir, "per_round_exact.svg"), "Exact bids, by round size",
               f"Share of rounds where tricks won = bid; {seed_note}", "cards dealt to each player",
               "exact bids (%)", [(AGENT, ks, [100 * t[5] for t in table], None),
                                  (OPP, ks, [100 * t[6] for t in table], None)], x_ticks=ks,
               y_fmt=lambda v: f"{v:.0f}%")

    # 2. Bid errors.
    labels = {-3: "≤ −3", -2: "−2", -1: "−1", 0: "0", 1: "+1", 2: "+2", 3: "≥ +3"}
    dist = [(e, 100 * errors[e][0] / rows, 100 * errors[e][1] / rows) for e in range(-3, 4)]
    write_csv(os.path.join(data_dir, "bid_error.csv"), ["tricks_minus_bid", "share", "opp_share"],
              [[e, f"{x:.3f}", f"{y:.3f}"] for e, x, y in dist])
    column_chart(os.path.join(fig_dir, "bid_error.svg"), "Tricks won minus tricks bid",
                 f"Share of rounds; 0 = exact bid; {seed_note}", [labels[e] for e, _, _ in dist],
                 [(AGENT, [x for _, x, _ in dist], None), (OPP, [y for _, _, y in dist], None)],
                 "share of rounds (%)", "negative = won fewer tricks than bid, positive = more",
                 y_fmt=lambda v: f"{v:.0f}%", value_fmt=lambda v: f"{v:.0f}%" if v >= 5 else "")

    # 3. Calibration of the bidding network: predicted score of its bid vs the score obtained, at a
    # table of heuristic agents (above) and at a table of copies of itself (the training setting).
    self_calib = defaultdict(lambda: [0.0, 0.0, 0])
    for r in analyze_rows(a.model, a.model, a.deals, a.seed):
        v = float(r["predicted"])
        c = self_calib[math.floor(v / 10)]
        c[0] += v
        c[1] += int(r["score"])
        c[2] += 1
    curves, table = [], []
    for label, cal in ((f"with 3 heuristic agents", calib), ("with 3 copies of itself", self_calib)):
        bins = [(b, c[0] / c[2], c[1] / c[2], c[2]) for b, c in sorted(cal.items()) if c[2] >= 200]
        curves.append((label, [b[1] for b in bins], [b[2] for b in bins], None))
        table += [[label, 10 * b, f"{pv:.2f}", f"{av:.2f}", n] for b, pv, av, n in bins]
        total = [sum(c[i] for c in cal.values()) for i in range(3)]
        table.append([label, "all", f"{total[0] / total[2]:.2f}", f"{total[1] / total[2]:.2f}", total[2]])
    write_csv(os.path.join(data_dir, "calibration.csv"), ["table", "bin_from", "predicted", "actual", "rounds"],
              table)
    xs = [x for c in curves for x in c[1] + c[2]]
    span = (min(xs), max(xs))
    line_chart(os.path.join(fig_dir, "calibration.svg"), "Does the bidding network know what its bid is worth?",
               "10-point bins of predicted score, at least 200 rounds each; gray line = perfect",
               "predicted round score of the chosen bid (points)", "actual mean round score (points)", curves,
               reference=[span, span], end_labels=False)
    write_csv(os.path.join(data_dir, "calibration_by_round.csv"), ["cards", "predicted", "actual"],
              [[k, f"{c[0] / c[2]:.2f}", f"{c[1] / c[2]:.2f}"] for k, c in sorted(calib_k.items())])

    # 4. Gain by bidding position.
    pos_rows = []
    for pos in sorted(by_pos):
        g, se = mean_se([c[0] / c[1] for c in by_pos[pos].values()])
        pos_rows.append((pos, g, 1.96 * se))
    write_csv(os.path.join(data_dir, "position.csv"), ["position", "gain_per_round", "ci95"],
              [[pos, f"{g:.2f}", f"{ci:.2f}"] for pos, g, ci in pos_rows])
    names = ["1st", "2nd", "3rd", "4th (dealer)"]
    column_chart(os.path.join(fig_dir, "position.svg"), "Gain over the heuristic, by bidding position",
                 f"Points per round, same cards and seat, 95% intervals; {a.deals:,} test deals",
                 [names[pos] if len(pos_rows) == 4 else str(pos + 1) for pos, _, _ in pos_rows],
                 [(AGENT, [g for _, g, _ in pos_rows], [ci for _, _, ci in pos_rows])], "points per round",
                 "bidding order (the first bidder sits left of the dealer and leads the first trick)",
                 value_fmt=lambda v: f"{v:+.1f}")

    # 5. Other table sizes (the model was trained for 4 players only).
    sizes = []
    for n in [int(x) for x in a.tables.split(",")]:
        out = subprocess.run([os.path.join(ROOT, "bin", "evaluate"), "--agent", a.model, "--players", str(n),
                              "--deals", str(a.deals), "--seed", a.seed, "--csv"],
                             capture_output=True, text=True, check=True).stdout
        r = next(csv.DictReader(out.splitlines()))
        rounds = 60 // n
        sizes.append((n, rounds, float(r["dup"]), 1.96 * float(r["dup_se"]), float(r["win"]),
                      float(r["bid_exact"]), float(r["bid_exact_opp"])))
    write_csv(os.path.join(data_dir, "table_sizes.csv"),
              ["players", "rounds", "dup", "dup_ci95", "win", "exact", "opp_exact"],
              [[n, k, f"{d:.2f}", f"{ci:.2f}", f"{w:.4f}", f"{e:.4f}", f"{eo:.4f}"] for n, k, d, ci, w, e, eo in sizes])
    column_chart(os.path.join(fig_dir, "table_sizes.svg"), "Gain over the heuristic at other table sizes",
                 "Points per round, 95% intervals; the model was trained for 4 players only",
                 [f"{n} players" for n, *_ in sizes],
                 [(AGENT, [d / k for _, k, d, *_ in sizes], [ci / k for _, k, _, ci, *_ in sizes])],
                 "duplicate gain per round", value_fmt=lambda v: f"{v:+.1f}")
    print(f"{rows} rounds analysed; tables in {data_dir}, figures in {fig_dir}")


if __name__ == "__main__":
    main()
