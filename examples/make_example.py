"""Generate a small synthetic exact-circle design as examples/example.svg.

Four flower repeats (two rings + centre + stalk line) and a band of three
curved rows — enough structure for the reader to prove repeats, courses and
a band, with no private catalogue involved.

Run:  python examples/make_example.py
Then: python -m rhoffline reduce --design examples/example.svg --board small
"""
import json
from pathlib import Path

import numpy as np


def line(p0, p1, step):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = int(round(np.hypot(*(p1 - p0)) / step))
    return p0 + np.outer(np.linspace(0, 1, n + 1), p1 - p0)


def ring(c, r, step):
    n = max(6, int(round(2 * np.pi * r / step)))
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]


def flower(c, step=4.3):
    """outer ring + inner ring + centre stone + one stalk line"""
    return np.vstack([ring(c, 12.0, step), ring(c, 6.0, step), [c],
                      line((c[0] + 15, c[1]), (c[0] + 60, c[1] + 10), step)])


def main():
    pts = [flower((60, 60)), flower((200, 60)), flower((60, 200)), flower((200, 200))]
    t = np.linspace(0, 1, 60)  # band of three parallel curved rows
    for k in range(3):
        y = 300 + 4.3 * 0.87 * k
        pts.append(np.c_[20 + 260 * t, y + 15 * np.sin(np.pi * t)])
    P = np.vstack(pts)
    hole = 3.1
    header = {"stones": len(P), "hole_mm": hole, "source_cdr": r"examples\flower.cdr"}
    out = Path(__file__).with_name("example.svg")
    circles = "\n".join(
        f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{hole / 2:.3f}"/>' for x, y in P)
    out.write_text(
        f'<!-- rhinestone template | {json.dumps(header)} -->\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="300mm" height="330mm" '
        f'viewBox="0 0 300 330">\n{circles}\n</svg>\n', encoding="utf-8")
    print(f"wrote {out} ({len(P)} stones)")


if __name__ == "__main__":
    main()
