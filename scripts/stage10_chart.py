"""The one Stage 10 figure: mean cost per request (log x) against successes out of 30 (y), one marker
per system. Filled = verified success, hollow = content-only success (same x), a dashed diamond for
the oracle (cheapest successful system per request, picked after grading, so optimistically biased). Median latency
is written beside each marker. Pure-Python SVG (matplotlib is not installed); static figure for the
note and the PDF, so no hover layer. Single hue: identity is carried by the direct labels, never by
colour alone.

    python scripts/stage10_chart.py eval/results/stage10/headline.json notes/stage10_cost_vs_success.svg
"""
import json
import math
import sys
from pathlib import Path

INK, MUTED, GRID, BLUE, SURFACE = "#1f2328", "#59636e", "#d0d7de", "#257de0", "#ffffff"
W, H = 720, 420
L, R, T, B = 70, 30, 40, 70                            # margins


def main(src: Path, dst: Path) -> None:
    data = json.loads(src.read_text(encoding="utf-8"))
    n = data["n"]
    versions = data["versions"]                        # name -> {cost_mean, success, content_only, latency_median}
    oracle = data.get("oracle")
    costs = [v["cost_mean"] for v in versions.values()] + ([oracle["cost_mean"]] if oracle else [])
    lo, hi = 10 ** math.floor(math.log10(min(costs))), 10 ** math.ceil(math.log10(max(costs)))
    if hi / lo < 10:
        hi *= 10
    x = lambda c: L + (math.log10(c) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (W - L - R)
    y = lambda s: T + (1 - s / n) * (H - T - B)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, sans-serif" font-size="12">',
           f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>']
    # grid and axes (recessive)
    for s in range(0, n + 1, 5):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(s):.1f}" y2="{y(s):.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{L - 8}" y="{y(s) + 4:.1f}" text-anchor="end" fill="{MUTED}">{s}</text>')
    c = lo
    while c <= hi * 1.001:
        out.append(f'<line x1="{x(c):.1f}" x2="{x(c):.1f}" y1="{T}" y2="{H - B}" stroke="{GRID}" stroke-width="1"/>')
        label = f"${c:g}" if c >= 0.01 else f"${c:.4f}".rstrip("0")
        out.append(f'<text x="{x(c):.1f}" y="{H - B + 18}" text-anchor="middle" fill="{MUTED}">{label}</text>')
        c *= 10
    out.append(f'<text x="{(L + W - R) / 2:.1f}" y="{H - 22}" text-anchor="middle" fill="{INK}">mean cost per request, USD (log scale; list prices of {data.get("price_date", "2026-12-14")})</text>')
    out.append(f'<text transform="translate(16,{(T + H - B) / 2:.1f}) rotate(-90)" text-anchor="middle" fill="{INK}">requests solved (of {n})</text>')
    # markers
    for name, v in versions.items():
        cx, cy, cy2 = x(v["cost_mean"]), y(v["success"]), y(v["content_only"])
        if v["content_only"] != v["success"]:
            out.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{cy:.1f}" y2="{cy2:.1f}" stroke="{BLUE}" stroke-width="2"/>')
            out.append(f'<circle cx="{cx:.1f}" cy="{cy2:.1f}" r="6" fill="{SURFACE}" stroke="{BLUE}" stroke-width="2"/>')
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{BLUE}" stroke="{SURFACE}" stroke-width="2"/>')
        right = cx > W - R - 150                                      # labels of right-most points sit to the left
        dx, dy = v.get("label_dx", -12 if right else 12), v.get("label_dy", 4)
        anchor = "end" if (right if "label_dx" not in v else v["label_dx"] < 0) else "start"
        out.append(f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anchor}" fill="{INK}" font-weight="600">{name}</text>')
        out.append(f'<text x="{cx + dx:.1f}" y="{cy + dy + 14:.1f}" text-anchor="{anchor}" fill="{MUTED}">{v["success"]}/{n} · median {v["latency_median"]:.1f} s'
                   + (f' · {v["budget_stops"]} budget stop{"s" if v["budget_stops"] != 1 else ""}' if v.get("budget_stops") else "") + '</text>')
    if oracle:
        cx, cy = x(oracle["cost_mean"]), y(oracle["success"])
        out.append(f'<polygon points="{cx:.1f},{cy - 8:.1f} {cx + 8:.1f},{cy:.1f} {cx:.1f},{cy + 8:.1f} {cx - 8:.1f},{cy:.1f}" fill="{SURFACE}" stroke="{MUTED}" stroke-width="2" stroke-dasharray="3 2"/>')
        odx, ody = oracle.get("label_dx", 12), oracle.get("label_dy", 4)
        anchor = "end" if odx < 0 else "start"
        out.append(f'<text x="{cx + odx:.1f}" y="{cy + ody:.1f}" text-anchor="{anchor}" fill="{MUTED}" font-weight="600">oracle</text>')
        out.append(f'<text x="{cx + odx:.1f}" y="{cy + ody + 14:.1f}" text-anchor="{anchor}" fill="{MUTED}">{oracle["success"]}/{n} · cheapest successful system (optimistic)</text>')
    # legend (filled / hollow is not colour, so it needs words)
    ly = T - 22
    out.append(f'<circle cx="{L + 6}" cy="{ly}" r="6" fill="{BLUE}"/><text x="{L + 18}" y="{ly + 4}" fill="{INK}">verified success</text>')
    out.append(f'<circle cx="{L + 136}" cy="{ly}" r="6" fill="{SURFACE}" stroke="{BLUE}" stroke-width="2"/><text x="{L + 148}" y="{ly + 4}" fill="{INK}">content-only success (provenance ignored)</text>')
    out.append("</svg>")
    dst.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {dst}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
