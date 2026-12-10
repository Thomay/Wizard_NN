"""Minimal SVG charts (Python standard library only): line charts and grouped
column charts, with light and dark themes following the reader's preference.
Shared by the scripts that draw the figures of the README and experiments/."""
import html
import math

# Reference categorical palette, in its validated order (light, dark).
SERIES = [("#257de0", "#338ced"), ("#f47230", "#e76624"), ("#00b894", "#00a888"), ("#f2a600", "#d28e05"),
          ("#ee7fac", "#e24d8b"), ("#008a17", "#0aac23"), ("#6a4ce2", "#9887ef"), ("#ec4647", "#eb6263")]
CHAR_WIDTH = 7  # approximate width of a 12px character, for layout


def nice_ticks(lo, hi, count=5):
    """Round tick values covering [lo, hi]."""
    step = 10 ** math.floor(math.log10((hi - lo) / count))
    for m in (1, 2, 2.5, 5, 10):
        if (hi - lo) / (m * step) <= count:
            step *= m
            break
    start = math.floor(lo / step + 1e-9) * step
    ticks = [start]
    while ticks[-1] < hi - 1e-9:
        ticks.append(round(ticks[-1] + step, 10))
    return ticks


def fmt(v):
    return f"{v:,.0f}" if abs(v) >= 10 or v == 0 else f"{v:.2g}"


def open_svg(width, height, title, subtitle=""):
    """SVG header, theme variables (--s0.. for series), background and titles."""
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
           f'height="{height}" font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif" font-size="12">',
           "<style>",
           ":root{--surface:#ffffff;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;--ref:#9c9c9c;"
           + "".join(f"--s{i}:{light};" for i, (light, _) in enumerate(SERIES)) + "}",
           "@media (prefers-color-scheme: dark){:root{--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;"
           "--grid:#303030;--axis:#474747;--ref:#6e6e6e;"
           + "".join(f"--s{i}:{dark};" for i, (_, dark) in enumerate(SERIES)) + "}}",
           "text{fill:var(--ink2)} .title{fill:var(--ink);font-size:14px;font-weight:600}",
           ".grid{stroke:var(--grid);stroke-width:1} .axis{stroke:var(--axis);stroke-width:1}",
           ".line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}",
           ".dot{stroke:var(--surface);stroke-width:2} .err{stroke:var(--ink2);stroke-width:1}",
           "</style>",
           f'<rect width="{width}" height="{height}" fill="var(--surface)"/>',
           f'<text class="title" x="16" y="24">{html.escape(title)}</text>']
    if subtitle:
        out.append(f'<text x="16" y="42">{html.escape(subtitle)}</text>')
    return out


def legend(out, x, y, entries, kind):
    """One row of legend entries [(label, color)] with line or square keys."""
    for label, color in entries:
        if kind == "line":
            out.append(f'<line x1="{x}" x2="{x + 16}" y1="{y - 4}" y2="{y - 4}" stroke="{color}" stroke-width="2"/>')
        else:
            out.append(f'<rect x="{x + 2}" y="{y - 10}" width="12" height="12" rx="3" fill="{color}"/>')
        out.append(f'<text x="{x + 22}" y="{y}">{html.escape(label)}</text>')
        x += 22 + CHAR_WIDTH * len(label) + 20


class Frame:
    """Plot area with a linear y scale, gridlines and y tick labels."""

    def __init__(self, out, width, height, top, lo, hi, y_label, y_fmt=fmt, left=64, bottom=48, right=24):
        pad = 0.05 * (hi - lo or 1)
        self.ticks = nice_ticks(lo - pad if lo < 0 or lo - pad > 0 else lo, hi + pad)
        self.lo, self.hi = min(self.ticks[0], lo), max(self.ticks[-1], hi)
        self.left, self.top = left, top
        self.w, self.h = width - left - right, height - top - bottom
        for t in self.ticks:
            out.append(f'<line class="grid" x1="{left}" x2="{left + self.w}" y1="{self.y(t):.1f}" y2="{self.y(t):.1f}"/>')
            out.append(f'<text x="{left - 8}" y="{self.y(t) + 4:.1f}" text-anchor="end">{y_fmt(t)}</text>')
        base = 0 if self.lo <= 0 <= self.hi else self.lo
        out.append(f'<line class="axis" x1="{left}" x2="{left + self.w}" y1="{self.y(base):.1f}" '
                   f'y2="{self.y(base):.1f}"/>')
        out.append(f'<text x="{left - 8}" y="{top - 12}" text-anchor="start">{html.escape(y_label)}</text>')
        self.base = base

    def y(self, v):
        return self.top + self.h * (1 - (v - self.lo) / (self.hi - self.lo))


def line_chart(path, title, subtitle, x_label, y_label, series, x_ticks=None, reference=None, y_fmt=fmt,
               width=680, height=400, end_labels=True):
    """series: [(label, xs, ys, band or None)], band = half-width of a confidence band.
    reference: optional [(x, y), ...] drawn as a thin neutral line (e.g. y = x)."""
    has_legend = len(series) > 1
    out = open_svg(width, height, title, subtitle)
    top = 96 if has_legend else 80
    if has_legend:
        legend(out, 16, 66, [(s[0], f"var(--s{i})") for i, s in enumerate(series)], "line")
    lo = min(min(y - (b[i] if b else 0) for i, y in enumerate(ys)) for _, _, ys, b in series)
    hi = max(max(y + (b[i] if b else 0) for i, y in enumerate(ys)) for _, _, ys, b in series)
    if reference:
        lo, hi = min(lo, min(p[1] for p in reference)), max(hi, max(p[1] for p in reference))
    right = 24 + (CHAR_WIDTH * 6 if end_labels else 0)
    f = Frame(out, width, height, top, lo, hi, y_label, y_fmt, right=right)
    all_x = [x for _, xs, _, _ in series for x in xs] + ([p[0] for p in reference] if reference else [])
    x_lo, x_hi = min(all_x), max(all_x)
    if x_ticks is None:
        x_ticks = nice_ticks(x_lo, x_hi)
        x_lo, x_hi = min(x_lo, x_ticks[0]), max(x_hi, x_ticks[-1])
    X = lambda x: f.left + f.w * (x - x_lo) / (x_hi - x_lo)
    for t in x_ticks:
        out.append(f'<text x="{X(t):.1f}" y="{f.top + f.h + 18}" text-anchor="middle">{fmt(t)}</text>')
    out.append(f'<text x="{f.left + f.w / 2}" y="{height - 10}" text-anchor="middle">{html.escape(x_label)}</text>')
    if reference:
        pts = " ".join(f"{X(x):.1f},{f.y(y):.1f}" for x, y in reference)
        out.append(f'<polyline points="{pts}" fill="none" stroke="var(--ref)" stroke-width="1"/>')
    for i, (label, xs, ys, band) in enumerate(series):
        color = f"var(--s{i})"
        if band:
            pts = [f"{X(x):.1f},{f.y(y + b):.1f}" for x, y, b in zip(xs, ys, band)]
            pts += [f"{X(x):.1f},{f.y(y - b):.1f}" for x, y, b in reversed(list(zip(xs, ys, band)))]
            out.append(f'<polygon points="{" ".join(pts)}" fill="{color}" fill-opacity="0.10"/>')
        pts = " ".join(f"{X(x):.1f},{f.y(y):.1f}" for x, y in zip(xs, ys))
        out.append(f'<polyline class="line" points="{pts}" stroke="{color}"/>')
        for x, y in zip(xs, ys):  # hover targets with native tooltips
            out.append(f'<circle cx="{X(x):.1f}" cy="{f.y(y):.1f}" r="7" fill="transparent">'
                       f"<title>{html.escape(label)}: {y:.1f} at {x:g}</title></circle>")
        out.append(f'<circle class="dot" cx="{X(xs[-1]):.1f}" cy="{f.y(ys[-1]):.1f}" r="4" fill="{color}"/>')
        if end_labels:
            out.append(f'<text x="{X(xs[-1]) + 8:.1f}" y="{f.y(ys[-1]) + 4:.1f}">{y_fmt(ys[-1])}</text>')
    out.append("</svg>")
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")


def _column(x, w, y0, y1, r=4):
    """Column from baseline y0 to data end y1, rounded only at the data end."""
    r = min(r, abs(y1 - y0) / 2, w / 2)
    if y1 <= y0:  # grows upwards
        return (f"M{x:.1f},{y0:.1f}V{y1 + r:.1f}Q{x:.1f},{y1:.1f} {x + r:.1f},{y1:.1f}H{x + w - r:.1f}"
                f"Q{x + w:.1f},{y1:.1f} {x + w:.1f},{y1 + r:.1f}V{y0:.1f}Z")
    return (f"M{x:.1f},{y0:.1f}V{y1 - r:.1f}Q{x:.1f},{y1:.1f} {x + r:.1f},{y1:.1f}H{x + w - r:.1f}"
            f"Q{x + w:.1f},{y1:.1f} {x + w:.1f},{y1 - r:.1f}V{y0:.1f}Z")


def column_chart(path, title, subtitle, categories, series, y_label, x_label="", y_fmt=fmt, value_fmt=None,
                 width=680, height=400, colors=None):
    """Grouped columns. series: [(label, values, errors or None)], errors = half-width
    of a 95% interval drawn as a whisker. value_fmt: label each column's cap."""
    has_legend = len(series) > 1
    out = open_svg(width, height, title, subtitle)
    top = 96 if has_legend else 80
    colors = colors or [f"var(--s{i})" for i in range(len(series))]
    if has_legend:
        legend(out, 16, 66, [(s[0], colors[i]) for i, s in enumerate(series)], "square")
    ends = [(v + (e[j] if e else 0), v - (e[j] if e else 0)) for _, vs, e in series for j, v in enumerate(vs)]
    lo, hi = min(0, min(b for _, b in ends)), max(0, max(a for a, _ in ends))
    f = Frame(out, width, height, top + (14 if value_fmt else 0), lo, hi, y_label, y_fmt)
    slot = f.w / len(categories)
    bar = min(24, (slot * 0.7 - 2 * (len(series) - 1)) / len(series))
    group = bar * len(series) + 2 * (len(series) - 1)
    for j, cat in enumerate(categories):
        cx = f.left + slot * (j + 0.5)
        out.append(f'<text x="{cx:.1f}" y="{f.top + f.h + 18}" text-anchor="middle">{html.escape(str(cat))}</text>')
        for i, (label, values, errors) in enumerate(series):
            v = values[j]
            x = cx - group / 2 + i * (bar + 2)
            out.append(f'<path d="{_column(x, bar, f.y(f.base), f.y(v))}" fill="{colors[i]}">'
                       f"<title>{html.escape(label)}, {html.escape(str(cat))}: {v:.1f}"
                       + (f" ± {errors[j]:.1f}" if errors else "") + "</title></path>")
            tip = v
            if errors:
                e, xm = errors[j], x + bar / 2
                out.append(f'<line class="err" x1="{xm:.1f}" x2="{xm:.1f}" y1="{f.y(v - e):.1f}" y2="{f.y(v + e):.1f}"/>')
                for yy in (v - e, v + e):
                    out.append(f'<line class="err" x1="{xm - 3:.1f}" x2="{xm + 3:.1f}" y1="{f.y(yy):.1f}" y2="{f.y(yy):.1f}"/>')
                tip = v + e if v >= 0 else v - e
            if value_fmt:
                dy = -6 if v >= 0 else 14
                out.append(f'<text x="{x + bar / 2:.1f}" y="{f.y(tip) + dy:.1f}" text-anchor="middle">'
                           f"{value_fmt(v)}</text>")
    if x_label:
        out.append(f'<text x="{f.left + f.w / 2}" y="{height - 10}" text-anchor="middle">{html.escape(x_label)}</text>')
    out.append("</svg>")
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")
