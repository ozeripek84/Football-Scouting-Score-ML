"""scout data | train | card NAME | rate FILE | serve | gate"""

import argparse
import json
import sys

import pandas as pd


def main() -> None:
    o = argparse.ArgumentParser(prog="scout", description=__doc__)
    do = o.add_subparsers(dest="do", required=True)
    do.add_parser("data", help="download both seasons (5 GB pass through, about half an hour)")
    do.add_parser("train", help="value every action, score every player, write web/model.json")
    c = do.add_parser("card", help="the card of one player of 2015/16")
    c.add_argument("name")
    r = do.add_parser("rate", help="rate players from a CSV file with box score numbers")
    r.add_argument("file")
    r.add_argument("--out", default="-")
    s = do.add_parser("serve", help="the service, at http://127.0.0.1:8000/docs")
    s.add_argument("--port", type=int, default=8000)
    g = do.add_parser("gate", help="exit 1 if the score follows players less well than asked")
    g.add_argument("--floor", type=float, required=True)
    a = o.parse_args()

    if a.do == "data":
        from . import actions, study

        for name in ("first", "second"):
            print(name, json.dumps(actions.check(actions.load(name))))
        print(study.linked()["status"].value_counts().to_dict())
    elif a.do == "train":
        from . import product

        print(json.dumps(product.train()))
    elif a.do == "card":
        from . import product

        try:
            print(json.dumps(product.card(a.name), indent=1, ensure_ascii=False))
        except LookupError as e:
            sys.exit(str(e))
    elif a.do == "rate":
        from . import boxscore

        model, rows = boxscore.load(), pd.read_csv(a.file)
        missing = {"place", "age", "minutes", *boxscore.NUMBERS} - set(rows.columns)
        if missing:
            sys.exit(f"Missing columns: {', '.join(sorted(missing))}")
        found = pd.DataFrame([boxscore.predict(model, r) for r in rows.to_dict("records")])
        found = found.drop(columns="trust").assign(outside=found["outside"].str.join(" "))
        kept = [k for k in rows if k not in found]
        pd.concat([rows[kept], found], axis=1).to_csv(
            sys.stdout if a.out == "-" else a.out, index=False, float_format="%.4f"
        )
    elif a.do == "serve":
        import uvicorn

        from .service import create

        uvicorn.run(create(), port=a.port)
    elif a.do == "gate":
        from . import boxscore, metrics, study

        half, _ = study.half()
        here = half[half["here"]]
        model = boxscore.load()
        box = metrics.spearman(
            metrics.within(boxscore.score(model, here), here["place"]),
            metrics.within(here["then_value"], here["place"]),
        )
        action = metrics.spearman(
            metrics.within(here["action"], here["place"]),
            metrics.within(here["then_value"], here["place"]),
        )
        print(
            f"first half to second half: action {action:.3f}, "
            f"small score {box:.3f} (which learned from these players)"
        )
        if action < a.floor:
            sys.exit(f"under the floor of {a.floor}")


if __name__ == "__main__":
    main()
