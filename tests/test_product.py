"""The product: training, card, small score, service, and the same numbers in JavaScript."""

import copy
import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
import same
from fastapi.testclient import TestClient

from football_scouting_score import boxscore, forecast, product, ratings, service, sources

R = np.random.default_rng(0)


@pytest.fixture(scope="session")
def small(tables, world, tmp_path_factory):
    """The small model, trained on the invented seasons."""
    folder = tmp_path_factory.mktemp("models")
    names = {str(k): {"names": [f"Player {k}"], "country": None} for k in world["talent"]}
    (world["folder"] / "first_names.json").write_text(json.dumps(names))
    before = product.FOLDER, boxscore.FILE
    product.FOLDER, boxscore.FILE = folder, folder / "model.json"
    product.train()
    yield boxscore.load(), boxscore.FILE
    product.FOLDER, boxscore.FILE = before


@pytest.fixture(params=["invented", "shipped"])
def model(request, small):
    if request.param == "invented":
        return small
    file = sources.ROOT / "web" / "model.json"
    if not file.exists():
        pytest.skip("web/model.json is not there yet")
    return json.loads(file.read_text()), file


def anyone(model: dict) -> dict:
    one = {"place": str(R.choice(ratings.GROUPS))}
    one |= {"age": float(R.uniform(15, 42)), "minutes": float(R.uniform(90, 4500))}
    return one | {n: int(R.integers(0, 1.2 * model["limits"][n][1] + 2)) for n in boxscore.NUMBERS}


def test_javascript_and_python_agree(model):
    ours, file = model
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    people = [anyone(ours) for _ in range(300)]
    script = (sources.ROOT / "web" / "model.js").as_uri()
    code = f"""import * as m from "{script}"; import fs from "fs";
      const model = JSON.parse(fs.readFileSync({json.dumps(str(file))}));
      const input = JSON.parse(fs.readFileSync(0));
      console.log(JSON.stringify(input.map((x) => m.predict(model, x))));"""
    r = subprocess.run(
        ["node", "--input-type=module", "-e", code],
        input=json.dumps(people), capture_output=True, text=True,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    for one, other in zip(people, json.loads(r.stdout), strict=True):
        mine = boxscore.predict(ours, one)
        assert mine.pop("outside") == other.pop("outside")
        assert mine.pop("trust") == pytest.approx(other.pop("trust"), abs=1e-12)
        assert mine == pytest.approx(other, abs=1e-9)


def test_one_and_many_agree(small, tables):
    ours, _ = small
    t = tables["years"].head(40)
    many = boxscore.score(ours, t)
    each = [boxscore.predict(ours, r)["value"] for r in t.to_dict("records")]
    np.testing.assert_allclose(each, many, atol=1e-9)


def test_few_minutes_give_a_wide_range_and_a_score_near_the_average(model):
    ours, _ = model
    one = anyone(ours) | {"place": "CF", "minutes": 300.0}
    many = {k: v * 10 if k in boxscore.NUMBERS else v for k, v in one.items()} | {"minutes": 3000.0}
    a, b = boxscore.predict(ours, one), boxscore.predict(ours, many)
    assert a["high"] - a["low"] > b["high"] - b["low"]
    assert all(a["trust"][n] <= b["trust"][n] for n in a["trust"])


def test_another_model_is_noticed(model):
    ours, _ = model
    assert same.apart(ours, ours, 200).max() == 0
    other = copy.deepcopy(ours)
    for place in other["places"].values():
        for n in place["numbers"].values():
            n["signal"] *= 0.3
    assert np.quantile(same.apart(ours, other, 1000), 0.95) > same.LIMIT


def test_the_file_holds_no_players(model):
    ours, _ = model
    assert set(ours) == {"places", "limits", "chance", "chance without score", "names"}
    assert set(ours["places"]) == set(ratings.GROUPS)


def test_card(small, tables):
    p = pd.read_parquet(product.FOLDER / "players.parquet")
    old = p["age"].idxmax()
    found = product.card(p.at[old, "name"])
    assert found["range"][0] < found["score"] < found["range"][1]
    assert len(found["stands out"]) == len(found["does little of"]) == 3
    assert len(found["younger and like him"]) == 5
    with pytest.raises(LookupError):
        product.card("Nobody at all")


def test_service(small):
    ours, _ = small
    client = TestClient(service.create(ours))
    one = {"place": "CM", "age": 22, "minutes": 1800} | dict.fromkeys(boxscore.NUMBERS, 5)
    good = client.post("/score", json=one)
    assert good.status_code == 200
    assert good.json()["value"] == pytest.approx(boxscore.predict(ours, one)["value"])
    for wrong in ({"age": 7}, {"place": "GK"}, {"goals": 6}, {"goals": -1}, {"height": 180}):
        assert client.post("/score", json=one | wrong).status_code == 422
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/monitor").json()["players"] == 1


def test_an_input_from_the_future_stops_the_training(tables):
    t = tables["years"]
    x = forecast.inputs(t, "action")
    forecast.check(x, t["top"], "2016-05-17", "2017-08-04")
    with pytest.raises(ValueError, match="end on"):
        forecast.check(x, t["top"], "2017-08-05", "2017-08-04")
    with pytest.raises(ValueError, match="nearly alone"):
        forecast.check(x.assign(later=t["top"] * 1.0), t["top"], "2016-05-17", "2017-08-04")
