"""The two charts of the README, as plain SVG."""

import math

BLUE, GRAY = "#257de0", "#8a8a8a"
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
FONT = 'font-family="system-ui, -apple-system, Segoe UI, sans-serif"'


def text(x, y, words, size=13, color=INK, anchor="start", weight=400) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{words}</text>'
    )


def line(x1, y1, x2, y2, color=GRID, width=1.0, dash="") -> str:
    dash = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{width}"{dash}/>'
    )


def svg(width: int, height: int, label: str, parts: list[str]) -> str:
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{label}" {FONT}>'
    )
    return "\n".join(
        [head, f'<rect width="{width}" height="{height}" fill="#ffffff"/>', *parts, "</svg>\n"]
    )


def dot(x: float, y: float, color: str) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="#ffffff" stroke-width="2"/>'  # noqa: E501


def two_years(m: dict) -> str:
    """One dot for each score with its 95% interval; the bar to beat is a line through all."""
    found = m["years"]["all"]["value"]
    rows = [
        ("Strength of the team, without him", "team", GRAY),
        ("Minutes played", "minutes", GRAY),
        ("Age and minutes: the bar", "age and minutes", GRAY),
        ("1. Goals and assists", "simple", BLUE),
        ("2. Expected goals and assists", "expected", BLUE),
        ("3. Value of every action", "action", BLUE),
        ("Small score, twelve numbers", "box score", BLUE),
        ("Age, minutes and action value", "age, minutes and action", BLUE),
    ]
    left, wide, top, step = 260, 380, 92, 34
    low = min(0.0, *(found[k]["low"] for _, k, _ in rows))
    low, high = math.floor(low * 10) / 10, math.ceil(max(found[k]["high"] for _, k, _ in rows) * 10)
    high /= 10

    def x(v: float) -> float:
        return left + (v - low) / (high - low) * wide

    bottom = top + step * len(rows)
    ticks = [round(low + i / 10, 1) for i in range(round((high - low) * 10) + 1)]
    parts = [
        text(20, 30, "What a score of 2015/16 says about 2017/18", 17, weight=600),
        text(20, 50, f"Rank correlation inside the position, {found['players']} players of the "
             "test. 0 is chance, 1 is certainty. Line: 95% interval.", 12, SOFT),
        *(line(x(t), top - 12, x(t), bottom) for t in ticks),
        *(text(x(t), bottom + 18, f"{t:.1f}", 12, SOFT, "middle") for t in ticks),
        line(x(found["age and minutes"]["value"]), top - 12, x(found["age and minutes"]["value"]),
             bottom, SOFT, 1.5, "6 4"),
    ]  # fmt: skip
    for i, (name, key, color) in enumerate(rows):
        d, y = found[key], top + step * i + 8
        parts += [
            text(left - 16, y + 4, name, 13, anchor="end"),
            line(x(d["low"]), y, x(d["high"]), y, color, 2),
            dot(x(d["value"]), y, color),
            text(left + wide + 16, y + 4, f"{d['value']:.2f}", 13),
        ]
    return svg(left + wide + 70, bottom + 34, "Rank correlation of each score with 2017/18", parts)


def signal(m: dict) -> str:
    """After how many minutes half of a difference is real, on a scale that doubles."""
    table = m["signal, 2015/16"]
    rows = sorted(table.items(), key=lambda i: i[1]["minutes"])
    left, wide, top, step = 230, 400, 92, 24
    marks = [50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]
    end = marks[-1] * 1.6

    def x(v: float) -> float:
        v = min(max(v, 40), end) if v == v else end
        return left + math.log(v / 40) / math.log(end / 40) * wide

    bottom = top + step * len(rows)
    parts = [
        text(20, 30, "How long one has to watch before a number is the player and not chance", 17,
             weight=600),
        text(20, 50, "Minutes after which half of the difference between two players is real. "
             "2015/16. Line: 95% interval.", 12, SOFT),
        *(line(x(t), top - 12, x(t), bottom) for t in marks),
        *(text(x(t), bottom + 18, f"{t:,}", 12, SOFT, "middle") for t in marks),
        line(x(3420), top - 12, x(3420), bottom, SOFT, 1.5, "6 4"),
        text(x(3420), top - 18, "a whole season", 12, SOFT, "middle"),
    ]  # fmt: skip
    for i, (name, d) in enumerate(rows):
        y = top + step * i + 4
        over = d["minutes"] > end
        parts += [
            text(left - 14, y + 4, name, 13, anchor="end"),
            line(x(d["low"]), y, x(d["high"]), y, BLUE, 2),
            "" if over else dot(x(d["minutes"]), y, BLUE),
            text(left + wide + 14, y + 4,
                 "never" if d["minutes"] > 99_999 else f"{round(d['minutes'], -1):,.0f}", 13),
        ]  # fmt: skip
    label = "Minutes until half of the difference between players is real"
    return svg(left + wide + 80, bottom + 34, label, [p for p in parts if p])


def draw(m: dict) -> dict[str, str]:
    return {"two-years.svg": two_years(m), "minutes.svg": signal(m)}
