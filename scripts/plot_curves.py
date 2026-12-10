#!/usr/bin/env python3
"""Learning curves from training logs, as a standalone SVG (standard library only).

usage: python3 scripts/plot_curves.py OUT.svg LOG.csv[=LABEL] ... [--metric dup] [--title TEXT]

Each LOG.csv is a log written by bin/train. The default metric is the
duplicate gain against the heuristic agent (points per game, with its 95%
confidence band). Up to 8 curves per chart; hovering a point shows its value.
"""
import argparse
import csv
import html

from svgchart import SERIES, fmt, nice_ticks

METRICS = {"dup": "Duplicate gain vs heuristic (points per game)", "score": "Score per game vs 3 heuristics",
           "win": "Win rate vs 3 heuristics", "bid_exact": "Exact bids vs heuristics",
           "play_loss": "Card-play training loss", "bid_loss": "Bidding training loss"}


def read_log(path):
    with open(path) as f:
        rows = [line for line in f if not line.startswith("#")]
    return list(csv.DictReader(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("logs", nargs="+", help="LOG.csv or LOG.csv=label")
    p.add_argument("--metric", default="dup", choices=sorted(METRICS))
    p.add_argument("--title", default="")
    p.add_argument("--skip-first", action="store_true", help="drop the evaluation at round 0")
    a = p.parse_args()
    if len(a.logs) > len(SERIES):
        p.error(f"at most {len(SERIES)} curves per chart: split them into several charts")

    series = []
    for item in a.logs:
        path, _, label = item.partition("=")
        rows = read_log(path)[1 if a.skip_first else 0:]
        xs = [int(r["rounds"]) / 1e6 for r in rows]
        scale = 100.0 if a.metric in ("win", "bid_exact") else 1.0
        ys = [float(r[a.metric]) * scale for r in rows]
        band = [1.96 * float(r["dup_se"]) for r in rows] if a.metric == "dup" else None
        series.append((label or path.rsplit("/", 1)[-1].removesuffix(".csv"), xs, ys, band))

    # The legend sits right of the plot: reserve room for its longest entry (~7 px per character).
    right = 56 + 7 * max(len(f"{label} ({ys[-1]:.0f})") for label, _, ys, _ in series)
    W, H, left, top, bottom = 600 + right, 420, 64, 48, 48
    pw, ph = W - left - right, H - top - bottom
    xmax = max(max(s[1]) for s in series)
    lo = min(min(y - (b[i] if b else 0) for i, y in enumerate(ys)) for _, _, ys, b in series)
    hi = max(max(y + (b[i] if b else 0) for i, y in enumerate(ys)) for _, _, ys, b in series)
    pad = 0.05 * (hi - lo or 1)
    yticks = nice_ticks(lo - pad, hi + pad)
    ylo, yhi = min(yticks[0], lo - pad), max(yticks[-1], hi + pad)
    xticks = nice_ticks(0, xmax)
    X = lambda x: left + pw * x / xmax
    Y = lambda y: top + ph * (1 - (y - ylo) / (yhi - ylo))

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           f'font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif" font-size="12">',
           "<style>",
           ":root{--surface:#ffffff;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;"
           + "".join(f"--s{i}:{light};" for i, (light, _) in enumerate(SERIES)) + "}",
           "@media (prefers-color-scheme: dark){:root{--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;"
           "--grid:#303030;--axis:#474747;" + "".join(f"--s{i}:{dark};" for i, (_, dark) in enumerate(SERIES))
           + "}}",
           "text{fill:var(--ink2)} .title{fill:var(--ink);font-size:14px;font-weight:600}",
           ".grid{stroke:var(--grid);stroke-width:1} .axis{stroke:var(--axis);stroke-width:1}",
           ".line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}",
           ".dot{stroke:var(--surface);stroke-width:2}",
           "</style>",
           f'<rect width="{W}" height="{H}" fill="var(--surface)"/>',
           f'<text class="title" x="{left}" y="22">{html.escape(a.title or METRICS[a.metric])}</text>']
    if a.title:
        out.append(f'<text x="{left}" y="38">{html.escape(METRICS[a.metric])}</text>')
    for t in yticks:
        out.append(f'<line class="grid" x1="{left}" x2="{left + pw}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>')
        out.append(f'<text x="{left - 8}" y="{Y(t) + 4:.1f}" text-anchor="end">{fmt(t)}</text>')
    if ylo < 0 < yhi:
        out.append(f'<line class="axis" x1="{left}" x2="{left + pw}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
    out.append(f'<line class="axis" x1="{left}" x2="{left + pw}" y1="{top + ph}" y2="{top + ph}"/>')
    for t in xticks:
        out.append(f'<text x="{X(t):.1f}" y="{top + ph + 18}" text-anchor="middle">{t:g}</text>')
    out.append(f'<text x="{left + pw / 2}" y="{H - 8}" text-anchor="middle">self-play rounds (millions)</text>')

    ends = []
    for i, (label, xs, ys, band) in enumerate(series):
        color = f"var(--s{i})"
        if band:  # 95% confidence band of the evaluation
            pts = [f"{X(x):.1f},{Y(y + b):.1f}" for x, y, b in zip(xs, ys, band)]
            pts += [f"{X(x):.1f},{Y(y - b):.1f}" for x, y, b in reversed(list(zip(xs, ys, band)))]
            out.append(f'<polygon points="{" ".join(pts)}" fill="{color}" fill-opacity="0.10"/>')
        pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(xs, ys))
        out.append(f'<polyline class="line" points="{pts}" stroke="{color}"/>')
        for x, y in zip(xs, ys):  # invisible hover targets with native tooltips
            out.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="7" fill="transparent">'
                       f"<title>{html.escape(label)}: {y:.1f} after {x:g}M rounds</title></circle>")
        out.append(f'<circle class="dot" cx="{X(xs[-1]):.1f}" cy="{Y(ys[-1]):.1f}" r="4" fill="{color}"/>')
        ends.append([Y(ys[-1]), label, ys[-1], color])

    # Legend on the right, in end-value order, each entry with a line key.
    ends.sort()
    for k, (_, label, value, color) in enumerate(ends):
        y = top + 8 + 20 * k
        x = left + pw + 16
        out.append(f'<line x1="{x}" x2="{x + 14}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="2"/>')
        out.append(f'<text x="{x + 20}" y="{y + 4}">{html.escape(label)} ({value:.0f})</text>')
    out.append("</svg>")
    with open(a.out, "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
