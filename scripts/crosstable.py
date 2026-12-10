#!/usr/bin/env python3
"""Duplicate-gain cross table between agents (Python standard library only).

usage: python3 scripts/crosstable.py SPEC[=LABEL] ... [--deals 2000] [--seed 9001]

Cell (row A, column B) is the duplicate gain of A seated with copies of B:
A's score minus what B scored with the same cards in the same seat, in points
per game, with its 95% confidence interval. A positive cell means A is
stronger than B. SPEC is random, heuristic or a model file.
"""
import argparse
import csv
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("agents", nargs="+")
    p.add_argument("--deals", type=int, default=2000)
    p.add_argument("--seed", default="9001")
    p.add_argument("--players", default="4")
    a = p.parse_args()
    agents = [(s.partition("=")[0], s.partition("=")[2] or s.partition("=")[0]) for s in a.agents]

    print("| agent \\ opponents | " + " | ".join(label for _, label in agents) + " |")
    print("|---" * (len(agents) + 1) + "|")
    for spec, label in agents:
        cells = []
        for opp_spec, _ in agents:
            if opp_spec == spec:
                cells.append("–")
                continue
            out = subprocess.run([os.path.join(ROOT, "bin", "evaluate"), "--agent", spec, "--opponent", opp_spec,
                                  "--deals", str(a.deals), "--seed", a.seed, "--players", a.players, "--csv"],
                                 capture_output=True, text=True, check=True).stdout
            r = next(csv.DictReader(out.splitlines()))
            cells.append(f"{float(r['dup']):+.1f} ± {1.96 * float(r['dup_se']):.1f}")
        print(f"| {label} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
