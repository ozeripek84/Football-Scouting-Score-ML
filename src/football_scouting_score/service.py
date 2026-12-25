"""A small service: twelve numbers of a season in, a score with its range out.

uv run scout serve
"""

from typing import Literal

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from . import boxscore, ratings

ENOUGH = 200  # with fewer players the drift is noise
PARTS = {"passes_done": ["forward"], "shots": ["goals"]}  # a part cannot exceed the whole


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _fits(self):
        for whole, parts in PARTS.items():
            for part in parts:
                if getattr(self, part) > getattr(self, whole):
                    raise ValueError(f"{part} is more than {whole}")
        return self


Player = create_model(
    "Player",
    __base__=_Base,
    place=(Literal[tuple(ratings.GROUPS)], Field(description="CB, FB, CM, AM or CF")),
    age=(float, Field(ge=14, le=50)),
    minutes=(float, Field(ge=90, le=6000)),
    **{n: (int, Field(ge=0, le=5000, description=d)) for n, d in boxscore.NUMBERS.items()},
)


class Answer(BaseModel):
    value: float
    low: float
    high: float
    rank: float
    rank_low: float
    rank_high: float
    chance: float
    chance_without_score: float
    trust: dict[str, float]
    outside: list[str]


def create(model: dict | None = None) -> FastAPI:
    model = model or boxscore.load()
    seen = np.zeros(4)
    app = FastAPI(
        title="Football scouting score",
        description="A portfolio project, not for commercial use. Data: StatsBomb, Wyscout.",
    )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "positions": ratings.GROUPS, "limits": model["limits"]}

    @app.post("/score")
    async def score(one: Player) -> Answer:  # async: one at a time, so the counts are right
        out = boxscore.predict(model, one.model_dump())
        seen[min(int(out["rank"] * 4), 3)] += 1
        return Answer(**out)

    @app.get("/monitor")
    async def monitor() -> dict:
        """Among many players a quarter should fall into every quarter; if not, the numbers that
        come in are counted in another way than those the model learned from."""
        n = int(seen.sum())
        if n < ENOUGH:
            return {"players": n, "drift": f"not judged before {ENOUGH} players"}
        share = np.clip(seen / n, 1e-4, None)
        psi = float(np.sum((share - 0.25) * np.log(share / 0.25)))
        return {"players": n, "quarters": (seen / n).round(3).tolist(), "psi": round(psi, 4),
                "alarm": psi > 0.25}  # fmt: skip

    return app
