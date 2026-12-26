"""Writes the tables, the charts and every number of the README and the model card from
evals/results/. With --check it changes nothing and stops if a number on the page is not the one
that was measured.

uv run python evals/readme.py [--check]
"""

import json
import re
import sys

import charts

from football_scouting_score.sources import ROOT

RESULTS = ROOT / "evals" / "results"
PAGES = [ROOT / "README.md", ROOT / "docs" / "RESULTS.md", ROOT / "docs" / "MODEL_CARD.md"]
SCORES = {  # name in the results: name on the page
    "minutes": "Minutes played",
    "age and minutes": "**Age and minutes**, the bar",
    "team": "Strength of the team, without him",
    "simple": "1. Simple: goals and assists",
    "expected": "2. Expected: xG and xA, pulled",
    "action": "3. Action value, pulled",
    "action, context": "3. with a mild correction for team and league",
    "box score": "Small score of the website",
    "age, minutes and action": "Age, minutes and action value",
}
WAYS = {
    "same club": "Same club",
    "other club, same league": "Other club, same league",
    "other league": "Other league",
}


def shown(d: dict) -> bool:
    return d["low"] is not None and (d["low"] > 0 or d["high"] < 0)


def corr(d: dict | None) -> str:
    if d is None or d["low"] is None:
        return "too few"
    return f"{d['value']:.2f} ({d['low']:.2f} to {d['high']:.2f})"


def diff(d: dict | None) -> str:
    if d is None or d["low"] is None:
        return "too few"
    text = f"{d['value']:+.2f} ({d['low']:+.2f} to {d['high']:+.2f})"
    return text if shown(d) else text + ", not shown"


def diff3(d: dict) -> str:
    text = f"{d['value']:+.3f} ({d['low']:+.3f} to {d['high']:+.3f})"
    return text if shown(d) else text + ", not shown"


def pct(v: float) -> str:
    return f"{100 * v:.0f}%"


def minutes(v: float) -> str:
    return "never" if v is None or not v < 99_999 else f"{round(v, -1):,.0f}"


def table(head: list[str], rows: list[list]) -> str:
    lines = [head, ["---"] + ["---:"] * (len(head) - 1), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines)


def main_table(m: dict) -> str:
    y = m["years"]

    def cell(way: str, score: str) -> str:
        d = y[way]["value"].get(score)
        return f"{d['value']:.2f}" if d else "too few"

    n = [y["all"]["value"]["players"], *(y[w]["value"]["players"] for w in WAYS)]
    rows = [
        [name, corr(y["all"]["value"][k]), *(cell(w, k) for w in WAYS)]
        for k, name in SCORES.items()
    ]
    names = [f"All {n[0]}", *(f"{w}, {i}" for w, i in zip(WAYS.values(), n[1:], strict=True))]
    return table(["Score of 2015/16", *names], rows)


def ways_table(m: dict) -> str:
    y = m["years"]
    rows = []
    for w, name in (WAYS | {"any other club": "Any other club"}).items():
        d = y[w]["value"]
        rows.append([name, d["players"], corr(d.get("action")), corr(d.get("expected")),
                     diff(d.get("action - age and minutes"))])  # fmt: skip
    head = ["What he did", "Players", "Action value", "xG and xA", "Action value against the bar"]
    return table(head, rows)


def moving_table(m: dict) -> str:
    names = {
        "other club - same club": "Another club against the same",
        "other league - same club": "Another league against the same club",
    }
    keys = ["age and minutes", "simple", "expected", "action"]
    found = m["years"]["lost by moving"]
    return table(
        ["Difference in the correlation", *(SCORES[k] for k in keys)],
        [[n, *(diff(found[k][s]) for s in keys)] for k, n in names.items() if k in found],
    )


RULERS = {
    "value": "Action value (built like score 3)",
    "xgxa": "Expected goals and assists",
    "ga": "Goals and assists",
    "plus_minus": "Goals while he is on the pitch, others taken out",
    "minutes": "Minutes",
}


def ruler_table(m: dict) -> str:
    rows = []
    for r, name in RULERS.items():
        d = m["years"]["all"][r]
        rows.append(
            [name, *(f"{d[k]['value']:.2f}" for k in ("age and minutes", "simple", "expected",
                                                       "action")),
             diff(d["action - age and minutes"]), diff(d["action - expected"])]
        )  # fmt: skip
    head = ["2017/18 measured by", "Age and minutes", "Simple", "xG and xA", "Action value",
            "Action value against the bar", "against xG and xA"]  # fmt: skip
    return table(head, rows)


def half_table(m: dict) -> str:
    d = m["half"]["value"]
    keys = ["minutes", "age and minutes", "team", "simple", "simple, pulled", "expected, raw",
            "expected", "action, raw", "action"]  # fmt: skip
    names = SCORES | {
        "simple, pulled": "1. pulled",
        "expected, raw": "2. not pulled",
        "action, raw": "3. not pulled",
    }
    two = m["years"]["all"]["value"]
    return table(
        ["Score", f"Half a season later, {d['players']}", f"Two years later, {two['players']}"],
        [[names[k], corr(d[k]), corr(two[k])] for k in keys],
    )


def pull_table(m: dict) -> str:
    a, b = m["half"]["value"], m["years"]["all"]["value"]
    rows = [
        [name, diff(a[k]), diff(b[k])]
        for k, name in (
            ("action - action, raw", "Action value: pulled against not pulled"),
            ("expected - expected, raw", "xG and xA: pulled against not pulled"),
            ("action, context - action", "Action value: with against without team and league"),
            ("action - minutes", "Action value against minutes"),
            ("action - simple", "Action value against goals and assists"),
            ("action - expected", "Action value against xG and xA"),
        )
    ]
    return table(["Difference on the same players", "Half a season", "Two years"], rows)


def chance_table(m: dict) -> str:
    c = m["chances"]
    names = {
        "minutes": "Minutes",
        "age and minutes": "**Age and minutes**, the bar",
        "age, minutes, simple": "and goals and assists",
        "age, minutes, expected": "and xG and xA",
        "age, minutes, action": "and action value",
        "age, minutes, action, context": "and action value, team and league corrected",
        "age, minutes, box score": "and the small score of the website",
    }
    rows = []
    for k, name in names.items():
        against = c.get(f"auc/{k} - age and minutes")
        found = c["found among the first"][k]
        rows.append([name, corr(c[f"auc/{k}"]), diff(against) if against else "",
                     f"{c[f'brier/{k}']['value']:.3f}", f"{found['50']} of 50",
                     f"{found['100']} of 100"])  # fmt: skip
    head = ["Known in 2016", "AUC", "Against the bar", "Brier score", "Got there, of the first 50",
            "of the first 100"]  # fmt: skip
    return table(head, rows)


def curve_table(m: dict) -> str:
    rows = [
        [i + 1, c["players"], f"{100 * c['said']:.0f}%", f"{100 * c['happened']:.0f}%"]
        for i, c in enumerate(m["chances"]["curve"])
    ]
    return table(["Group, from unlikely to likely", "Players", "Said", "Happened"], rows)


def scout_table(m: dict) -> str:
    s = m["scout list"]
    a, b = s["all positions"], s["attackers"]
    names = {
        "minutes": "Minutes played",
        "simple": "1. Goals and assists",
        "expected": "2. xG and xA",
        "action": "3. Action value",
        "action, context": "3. with team and league corrected",
        "box score": "Small score of the website",
    }
    rows = [
        [name, f"{a[k]['top quarter']} of {a['size']}",
         f"{a[k]['low']:.0f} to {a[k]['high']:.0f}", a[k]["regular"],
         f"{b[k]['top quarter']} of {b['size']}"]
        for k, name in names.items()
    ]  # fmt: skip
    rows.append([
        "Drawn blindly", f"{a['size'] * a['share of all']:.1f} of {a['size']}", "", "",
        f"{b['size'] * b['share of all']:.1f} of {b['size']}",
    ])  # fmt: skip
    head = ["The first 20 by", "In the top quarter two years later", "95% interval",
            "Still a regular", "Only wide players and forwards"]  # fmt: skip
    return table(head, rows)


def signal_rows(m: dict) -> list[tuple[str, dict, dict]]:
    a, b = m["signal, 2015/16"], m["signal, 2017/18"]
    return [(k, a[k], b[k]) for k in sorted(a, key=lambda k: a[k]["minutes"])]


def signal_table(m: dict) -> str:
    rows = [
        [k, minutes(a["minutes"]), f"{minutes(a['low'])} to {minutes(a['high'])}",
         minutes(b["minutes"]), f"{a['odd against even']:.2f}",
         f"{a['odd against even, by the formula']:.2f}"]
        for k, a, b in signal_rows(m)
    ]  # fmt: skip
    head = ["Number", "Minutes, 2015/16", "95% interval", "Minutes, 2017/18",
            "Odd against even matches", "as the formula says"]  # fmt: skip
    return table(head, rows)


def range_table(m: dict) -> str:
    def cell(name: str, key: tuple, what: str, show) -> str:
        rows = {(d["minutes from"], d["minutes to"]): d for d in m["ranges"][name]}
        return show(rows[key][what]) if key in rows and rows[key]["players"] >= 20 else "too few"

    two = [("two years, chance alone", "inside", pct), ("two years", "inside", pct)]
    columns = [("half a season", "inside", pct), *two]
    columns += [("half a season", "width", SHOW["f2"]), ("two years", "width", SHOW["f2"])]
    rows = [
        [name, *(cell(n, key, what, show) for n, what, show in columns)]
        for name, key in (
            ("300 to 900", (300, 900)),
            ("900 to 1,800", (900, 1800)),
            ("1,800 and more", (1800, None)),
            ("all", (300, None)),
        )
    ]
    head = ["Minutes seen", "Held, half a season", "Held, two years, chance alone",
            "Held, two years, with real change", "Width, half a season",
            "Width, two years"]  # fmt: skip
    return table(head, rows)


def gone_table(m: dict) -> str:
    g = m["who is gone"]
    fates = ["not in the five leagues", "there, but no regular", "regular"]
    rows = []
    for what in ("all", "minutes seen", "age", "action score", "league"):
        keys = list(g[what])
        order = {"300 to 900": 0, "900 to 1800": 1, "1800 and more": 2, "under 23": 0,
                 "23 to 28": 1, "29 and older": 2, "last quarter": 0, "third": 1, "second": 2,
                 "first quarter": 3}  # fmt: skip
        for k in sorted(keys, key=lambda k: order.get(k, 0)):
            d = g[what][k]
            k = {"third": "third quarter", "second": "second quarter"}.get(k, k)
            name = f"{what}: {k}" if what != "all" else "All"
            rows.append([name, f"{d['players']:,}", *(pct(d.get(f, 0)) for f in fates)])
    head = ["In 2015/16", "Players", "Not in the five leagues", "There, under 900 minutes",
            "A regular"]  # fmt: skip
    return table(head, rows)


def weight_table(m: dict) -> str:
    w, y = m["who is gone"]["weighted to look like all"], m["years"]["all"]["value"]
    names = {k: SCORES[k] for k in w}
    return table(
        ["Score", "As measured", "Weighted to look like all"],
        [[names[k], f"{y[k]['value']:.2f}", f"{v:.2f}"] for k, v in w.items()],
    )


def group_table(m: dict) -> str:
    y = m["years"]
    rows = []
    for what in ("by position", "by age", "by minutes seen", "by league"):
        for k, d in y[what].items():
            if "action" in d:
                name = f"{what.removeprefix('by ')}: {k}"
                rows.append([name, d["players"], *(corr(d[s]) for s in (
                    "age and minutes", "expected", "action"))])  # fmt: skip
    return table(["Group", "Players", "Age and minutes", "xG and xA", "Action value"], rows)


def germany_table(m: dict) -> str:
    a, b = m["years"]["all"]["value"], m["years"]["without Germany"]
    keys = ["age and minutes", "expected", "action"]
    rows = [[SCORES[k], corr(a[k]), corr(b[k])] for k in keys]
    k = "action - age and minutes"
    rows.append(["Action value against the bar", diff(a[k]), diff(b[k])])
    return table(["", f"With Germany, {a['players']}", f"Without Germany, {b['players']}"], rows)


def similar_table(m: dict) -> str:
    s = m["similar"]
    names = {
        "place of the five among all, two years later": "His five nearest younger players",
        "the same without team-mates": "The same, team-mates left out",
        "place of the player himself": "He himself",
    }
    rows = [
        [name, s[k]["players"], f"{s[k]['value']:.2f} ({s[k]['low']:.2f} to {s[k]['high']:.2f})"]
        for k, name in names.items()
    ]
    return table(["Two years later", "Players", "Place, 0 is nearest, 0.5 is chance"], rows)


def fading_table(m: dict) -> str:
    return table(
        ["Part of 2017/18", "Players", "Action value of 2015/16 against it"],
        [[f"{f['from'][:10]} to {f['to'][:10]}", f["players"], corr(f)] for f in m["fading"]],
    )


def drift_table(m: dict) -> str:
    rows = [
        [d["month"], f"{d['shots']:,}", d["goals"], f"{d['expected']:.0f}",
         f"{d['psi distance']:.3f}", f"{d['psi angle']:.3f}", "**rings**" if d["alarm"] else ""]
        for d in m["drift"]["months"]
    ]  # fmt: skip
    head = ["Month", "Shots", "Goals", "Expected", "PSI, distance", "PSI, angle", "Alarm"]
    return table(head, rows)


def provider_table(m: dict) -> str:
    p = m["providers"]
    names = {
        "minutes": "Minutes", "passes": "Passes", "passes_done": "Completed passes",
        "forward": "Passes that gain 10 m", "crosses": "Crosses", "take_ons": "Dribbles tried",
        "tackles": "Tackles", "interceptions": "Interceptions", "clearances": "Clearances",
        "shots": "Shots", "goals": "Goals", "assists": "Assists",
        "key_passes": "Passes before a shot", "xg": "Expected goals", "xa": "Expected assists",
        "value": "Action value",
    }  # fmt: skip
    rows = [
        [name, f"{p[k]['wyscout per statsbomb']:.2f}", f"{p[k]['spearman']:.2f}"]
        for k, name in names.items()
        if k in p and p[k]["wyscout per statsbomb"] is not None
    ]
    return table(["Same matches", "Wyscout per StatsBomb", "Order of the players agrees"], rows)


def cost_table(m: dict) -> str:
    c = m["cost"]
    rows = [
        [name, f"{c[k]['training, s']:.0f}", f"{c[k]['rating a season, s']:.1f}",
         f"{c[k]['size, MB']:.1f}" if "size, MB" in c[k] else "under 0.1"]
        for k, name in (("simple", "1. Goals and assists"), ("expected", "2. xG and xA"),
                        ("action", "3. Action value"))
    ]  # fmt: skip
    return table(["Score", "Training, s", "Rating a season, s", "Size, MB"], rows)


def tuning_table(m: dict) -> str:
    t = m["tuning"]
    rows = [
        [k, f"{v['score']['auc']:.3f}", f"{v['concede']['auc']:.3f}", f"{v['sum']:.5f}",
         "chosen" if k == t["chosen"] else ""]
        for k, v in t["value model"].items()
    ]  # fmt: skip
    head = ["Trees", "AUC, scores", "AUC, concedes", "Log loss, both", ""]
    return table(head, rows)


def context_table(m: dict) -> str:
    tried = m["tuning"]["context"]
    leagues = sorted({c["league"] for c in tried})
    rows = []
    for team in sorted({c["team"] for c in tried}):
        found = {c["league"]: c["spearman"] for c in tried if c["team"] == team}
        rows.append([f"{pct(team)} of the team's strength", *(f"{found[g]:.2f}" for g in leagues)])
    names = ["league: none", "league: its share of a goal", "league: twice that"]
    return table(["Taken away", *names], rows)


def card_table(m: dict) -> str:
    c = m["card"]
    low, high = c["ahead of, range"]
    a, b = c["range"]
    rows = [
        ["Player", f"{c['name']}, {c['age']:.0f}, {c['position']}, {c['minutes']:,} minutes"],
        ["Goals added per 90", f"{c['score']:.2f}, range {a:.2f} to {b:.2f}"],
        ["Ahead of", f"{pct(c['ahead of'])} of the midfielders, range {pct(low)} to {pct(high)}"],
        ["Stands out by", ", ".join(c["stands out"])],
        ["Younger and like him", ", ".join(c["younger and like him"])],
    ]  # fmt: skip
    return table(["Card", "2015/16"], rows).replace("---:", "---")


TABLES = {
    "main": main_table,
    "ways": ways_table,
    "moving": moving_table,
    "rulers": ruler_table,
    "half": half_table,
    "pull": pull_table,
    "chances": chance_table,
    "curve": curve_table,
    "scout": scout_table,
    "signal": signal_table,
    "ranges": range_table,
    "gone": gone_table,
    "weights": weight_table,
    "groups": group_table,
    "germany": germany_table,
    "similar": similar_table,
    "fading": fading_table,
    "drift": drift_table,
    "providers": provider_table,
    "cost": cost_table,
    "tuning": tuning_table,
    "context": context_table,
    "card": card_table,
}
SHOW = {
    "corr": corr,
    "diff": diff,
    "diff3": diff3,
    "pct": pct,
    "min": minutes,
    "n": lambda v: f"{v:,.0f}",
    "f2v": lambda d: f"{d['value']:.2f}",
    "f1": lambda v: f"{v:.1f}",
    "f2": lambda v: f"{v:.2f}",
    "f3": lambda v: f"{v:.3f}",
    "f4": lambda v: f"{v:.4f}",
    "text": str,
}


def value(m: dict, path: str) -> str:
    """'years/all/value/action:corr' is one number of the results; // is a slash in a name."""
    path, how = path.rsplit(":", 1)
    for step in path.replace("//", "\0").split("/"):
        step = step.replace("\0", "/")
        m = m[int(step)] if isinstance(m, list) else m[step]
    return SHOW[how](m)


def fill(page: str, m: dict) -> str:
    def block(found) -> str:
        return f"<!-- table {found[1]} -->\n{TABLES[found[1]](m)}\n<!-- /table -->"

    page = re.sub(r"<!-- table (.+?) -->\n.*?<!-- /table -->", block, page, flags=re.S)
    return re.sub(
        r"<!--=(.+?)-->.*?<!--/-->", lambda f: f"<!--={f[1]}-->{value(m, f[1])}<!--/-->", page
    )


def results() -> dict:
    m = json.loads((RESULTS / "test.json").read_text())
    for name in ("tuning", "links", "card", "small", "rebuilt"):
        m[name if name != "links" else "audit"] = json.loads((RESULTS / f"{name}.json").read_text())
    near = m["similar"]
    near["nearer than"] = 1 - near["place of the five among all, two years later"]["value"]
    near["himself nearer than"] = 1 - near["place of the player himself"]["value"]
    return m


def main() -> None:
    m, wrong = results(), []
    for name, svg in charts.draw(m).items():
        file = ROOT / "docs" / name
        if not file.exists() or file.read_text() != svg:
            wrong.append(name)
            if "--check" not in sys.argv:
                file.write_text(svg)
    for page in PAGES:
        old = page.read_text()
        new = fill(old, m)
        if old != new:
            wrong.append(page.name)
            if "--check" not in sys.argv:
                page.write_text(new)
    if "--check" in sys.argv and wrong:
        raise SystemExit(f"Not the measured numbers: {', '.join(wrong)}")
    print("changed: " + ", ".join(wrong) if wrong else "every number is the measured one")


if __name__ == "__main__":
    main()
