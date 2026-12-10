#!/usr/bin/env python3
"""Hyperparameter sweeps for the Wizard agent (Python standard library only).

A stage trains several configurations in parallel (a few OpenMP threads
each), then evaluates every final model on fresh deals (a seed never used
during training) against the heuristic agent, and writes
experiments/runs/<stage>/results.csv plus a summary table on stdout.

Each stage changes a few settings of its base configuration, the best one
found by the previous stages; experiments/README.md records the outcomes.

usage: python3 scripts/sweep.py STAGE [--jobs 4] [--threads 4] [--rounds N] [--deals N] [--only NAME...]
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "bin", "train")
EVALUATE = os.path.join(ROOT, "bin", "evaluate")
FINAL_EVAL_SEED = "4242"  # differs from the seed of the evaluations made during training

# Configuration of the first stage: train.c's original defaults, spelled out in
# full so that every stage stays reproducible when train.c's defaults change.
BASE_SCHEDULE = {
    "play-hidden": "256,256", "bid-hidden": "128,128", "activation": "relu",
    "lr": "3e-4", "bid-lr": "3e-4", "lr-end": "1",
    "batch": "256", "bid-batch": "64", "rounds-per-iter": "256", "epochs": "1",
    "epsilon": "0.05", "bid-epsilon": "0.05", "epsilon-end": "1",
    "reward-scale": "0.01", "weight-avg": "0",
}
# Each later stage starts from the best configuration of the previous ones.
BASE_ARCH = {**BASE_SCHEDULE, "lr-end": "0.1"}           # decaying lr wins; constant epsilon 0.05 wins
BASE_DEPTH = {**BASE_ARCH, "play-hidden": "256,256,256"}  # 3 hidden layers win; lr 3e-4 wins
BASE_DATA = BASE_DEPTH                                    # no deeper/wider variant is clearly better
BASE_FINAL = {**BASE_DATA, "epsilon": "0.1", "bid-epsilon": "0.1"}  # more exploration wins; others tie or lose

EXPLORATION = [("eps0.05", {}),
               ("eps0.01", {"epsilon": "0.01", "bid-epsilon": "0.01"}),
               ("eps0.1to0.01", {"epsilon": "0.1", "bid-epsilon": "0.1", "epsilon-end": "0.1"})]

SHORT = {"play-hidden": "h", "bid-hidden": "bh", "epsilon": "eps", "bid-epsilon": "beps", "batch": "b",
         "bid-batch": "bb", "rounds-per-iter": "rpi", "epochs": "ep", "activation": "", "lr-end": "lrend",
         "epsilon-end": "epsend"}


def grid(**axes):
    """All combinations of the given settings, named after their values (e.g. h256x256_lr3e-4)."""
    runs = [("", {})]
    for key, values in axes.items():
        key = key.replace("_", "-")
        label = SHORT.get(key, key)
        runs = [(f"{name}_{label}{v.replace(',', 'x')}".lstrip("_"), {**cfg, key: v})
                for name, cfg in runs for v in values]
    return runs


# stage name -> (base configuration, [(run name, settings changed from the base)])
STAGES = {
    # Constant vs linearly decaying learning rate, crossed with three exploration schedules.
    "schedule": (BASE_SCHEDULE, [(f"{lr_name}_{eps_name}", {**lr_cfg, **eps_cfg})
                                 for lr_name, lr_cfg in [("lrconst", {"lr-end": "1"}), ("lrdecay", {"lr-end": "0.1"})]
                                 for eps_name, eps_cfg in EXPLORATION]),
    # Card-play network size and learning rate (the same rate for both networks),
    # plus two extra seeds of the base configuration to measure run-to-run noise.
    # Listed longest first so that parallel slots finish together.
    "arch": (BASE_ARCH, grid(**{"play-hidden": ["512,512", "256,256,256", "256,256", "128,128"]},
                             lr=["3e-4", "1e-3"])
             + [("h256x256_lr1e-4", {"lr": "1e-4"}), ("seed2", {"seed": "2"}), ("seed3", {"seed": "3"})]),
    # Stage "arch" found a third hidden layer much better: check it with two more
    # seeds, and try a fourth layer, wider layers and a deeper bidding network.
    "depth": (BASE_DEPTH, [("seed2", {"seed": "2"}), ("seed3", {"seed": "3"}),
                           ("h256x256x256x256", {"play-hidden": "256,256,256,256"}),
                           ("h384x384x384", {"play-hidden": "384,384,384"}),
                           ("bh128x128x128", {"bid-hidden": "128,128,128"})]),
    # How self-play data is used (minibatch size, rounds per learning phase, passes
    # over each batch), the hidden activation, the bidding network width, more
    # exploration, and two ways to reduce the noise of the final weights.
    "data": (BASE_DATA, [("ep2", {"epochs": "2"}), ("b128", {"batch": "128"}), ("b1024", {"batch": "1024"}),
                         ("rpi64", {"rounds-per-iter": "64"}), ("rpi1024", {"rounds-per-iter": "1024"}),
                         ("tanh", {"activation": "tanh"}), ("bh256x256", {"bid-hidden": "256,256"}),
                         ("eps0.1", {"epsilon": "0.1", "bid-epsilon": "0.1"}),
                         ("eps0.2", {"epsilon": "0.2", "bid-epsilon": "0.2"}),
                         ("avg0.9999", {"weight-avg": "0.9999"}), ("lrend0.01", {"lr-end": "0.01"})]),
    # The adopted configuration with a 5x longer budget (run with --rounds 10000000)
    # and two seeds; snapshots allow head-to-head comparisons along training.
    "final": (BASE_FINAL, [("seed1", {"snapshot-every": "2000000"}),
                           ("seed2", {"seed": "2", "snapshot-every": "2000000"})]),
}


def read_last_row(prefix):
    """Last evaluation line of a training log, or None."""
    try:
        with open(prefix + ".csv") as f:
            rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
        return rows[-1] if rows else None
    except FileNotFoundError:
        return None


def finished_rounds(prefix):
    row = read_last_row(prefix)
    return int(row["rounds"]) if row and os.path.exists(prefix + ".bin") else 0


def run_config(stage_dir, base, name, overrides, args):
    cfg = {**base, **overrides}
    if "lr" in overrides and "bid-lr" not in overrides:
        cfg["bid-lr"] = overrides["lr"]
    prefix = os.path.join(stage_dir, name)
    cmd = [TRAIN, "--out", prefix, "--rounds", str(args.rounds), "--eval-every", str(args.rounds // 20),
           "--eval-deals", "250", "--threads", str(args.threads)]
    for key, value in cfg.items():
        cmd += [f"--{key}", value]
    start = time.time()
    try:
        if finished_rounds(prefix) >= args.rounds:  # resume: this training already completed
            train_seconds = float(read_last_row(prefix)["seconds"])
        else:
            with open(prefix + ".log", "w") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            train_seconds = time.time() - start
        out = subprocess.run([EVALUATE, "--agent", prefix + ".bin", "--opponent", "heuristic", "--deals",
                              str(args.deals), "--seed", FINAL_EVAL_SEED, "--threads", str(args.threads),
                              "--csv"], capture_output=True, text=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        print(f"  FAILED {name}: {e} (see {prefix}.log)", flush=True)
        return None
    row = next(csv.DictReader(out.splitlines()))
    row = {"name": name, **{k: v for k, v in row.items() if k not in ("agent", "opponent")},
           "train_seconds": f"{train_seconds:.0f}", "config": " ".join(f"{k}={v}" for k, v in cfg.items())}
    print(f"  done {name}: duplicate gain {float(row['dup']):+.1f} +/- {1.96 * float(row['dup_se']):.1f} "
          f"({train_seconds:.0f} s)", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=sorted(STAGES))
    parser.add_argument("--jobs", type=int, default=4, help="trainings run at the same time")
    parser.add_argument("--threads", type=int, default=4, help="OpenMP threads per training")
    parser.add_argument("--rounds", type=int, default=2_000_000, help="self-play rounds per training")
    parser.add_argument("--deals", type=int, default=2000, help="deals for the final evaluation")
    parser.add_argument("--only", nargs="*", help="run only these configurations")
    args = parser.parse_args()

    stage_dir = os.path.join(ROOT, "experiments", "runs", args.stage)
    os.makedirs(stage_dir, exist_ok=True)
    base, stage_runs = STAGES[args.stage]
    runs = [(n, o) for n, o in stage_runs if not args.only or n in args.only]
    if not runs:
        parser.error("no configuration of this stage matches --only")
    print(f"stage {args.stage}: {len(runs)} trainings of {args.rounds} rounds, {args.jobs} at a time", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = [row for row in pool.map(lambda r: run_config(stage_dir, base, r[0], r[1], args), runs) if row]
    if not rows:
        return 1

    results = os.path.join(stage_dir, "results.csv")
    if os.path.exists(results):  # keep the results of configurations not run this time
        with open(results) as f:
            done = {r["name"] for r in rows}
            rows += [r for r in csv.DictReader(f) if r["name"] not in done]
    with open(results, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rows.sort(key=lambda r: -float(r["dup"]))
    print(f"\n| configuration | duplicate gain vs heuristic | win rate | exact bids | training time |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['name']} | {float(r['dup']):+.1f} ± {1.96 * float(r['dup_se']):.1f} | "
              f"{100 * float(r['win']):.1f}% | {100 * float(r['bid_exact']):.1f}% | {r['train_seconds']} s |")
    print(f"\nresults written to {results}")


if __name__ == "__main__":
    sys.exit(main())
