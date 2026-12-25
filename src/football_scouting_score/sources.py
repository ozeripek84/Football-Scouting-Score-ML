"""Where the data comes from, and nothing else. No account, no key.

StatsBomb open data   2015/16, five leagues   user agreement: not commercial, name and logo
Wyscout open data     2017/18, five leagues   CC BY 4.0
Wikidata              dates of birth, clubs   CC0
openfootball          Champions League scores CC0

Nothing that is downloaded goes into the repository.
"""

import csv
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

# fixed versions, so that a later change of the publisher cannot change a result in silence
STATSBOMB = "https://raw.githubusercontent.com/statsbomb/open-data/"
STATSBOMB_VERSION = "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"
# The list of matches of the Bundesliga was cut from 306 to 34 by accident in May 2026; the matches
# are still there. A maintainer called it a mistake: github.com/statsbomb/open-data/pull/81
STATSBOMB_LISTS = {9: "b878744c829ac326f4560fbab37e084b03abe44d"}
OPENFOOTBALL = "https://raw.githubusercontent.com/openfootball/champions-league/"
OPENFOOTBALL_VERSION = "abfaeddc2ee3d14f99ecc163c9ddb46cb4d67cef"
WYSCOUT = "https://ndownloader.figshare.com/files/"
WYSCOUT_FILES = {  # number at figshare, MD5 as published there
    "players.json": ("15073721", "f28ddf6326281efeda6488b2169f5609"),
    "teams.json": ("15073697", "1381ff9449f21105090729cf0e086b5b"),
    "competitions.json": ("15073685", "3dc210a4805dda5337b0ff9f7eaa407a"),
    "matches.zip": ("14464622", "51d80beb17480919f69a53a0152c2d71"),
    "events.zip": ("14464685", "7c20e8647e7eda58d7838a0c7b1ec6ab"),
}
WIKIDATA = "https://query.wikidata.org/sparql"

LEAGUES = {  # our name: number at StatsBomb, number and file name at Wyscout
    "England": (2, 364),
    "France": (7, 412),
    "Germany": (9, 426),
    "Italy": (12, 524),
    "Spain": (11, 795),
}
SEASON = 27  # 2015/16 at StatsBomb


def fetch(url: str, tries: int = 5) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "football-scouting-research/0.1"})
    for n in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=120) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if getattr(e, "code", None) == 404 or n == tries - 1:
                raise
            time.sleep(5 * 2**n)
    raise AssertionError


def statsbomb(path: str, version: str = STATSBOMB_VERSION) -> list:
    """One file of StatsBomb. Match files are not kept: together they are over 5 GB."""
    return json.loads(fetch(f"{STATSBOMB}{version}/data/{path}"))


def statsbomb_matches(league: str) -> list[dict]:
    number = LEAGUES[league][0]
    version = STATSBOMB_LISTS.get(number, STATSBOMB_VERSION)
    return statsbomb(f"matches/{number}/{SEASON}.json", version)


def wyscout() -> Path:
    """The folder with Wyscout's files; downloads what is missing and checks it."""
    folder = DATA / "wyscout"
    folder.mkdir(parents=True, exist_ok=True)
    for name, (number, md5) in WYSCOUT_FILES.items():
        file = folder / name
        if not file.exists():
            content = fetch(WYSCOUT + number)
            found = hashlib.md5(content).hexdigest()
            if found != md5:
                raise ValueError(f"{name}: not the file that was published (MD5 {found})")
            file.write_bytes(content)
            if name.endswith(".zip"):
                zipfile.ZipFile(file).extractall(folder)
    return folder


def clubs() -> dict[tuple[str, int], str]:
    """(provider, its number) -> the club at Wikidata. Every line was read and checked."""
    with open(Path(__file__).with_name("clubs.csv"), encoding="utf-8") as f:
        return {(r["provider"], int(r["number"])): r["club"] for r in csv.DictReader(f)}


def _text(s: str) -> str:
    return s.encode().decode("unicode_escape")  # Wyscout writes the code of é, not é


def second_players(spells) -> dict[int, dict]:
    """Everybody who played in 2017/18, as link.py wants it. `spells`: who played, for whom."""
    club = clubs()
    teams = spells.groupby("player")["team"].agg(set)
    out = {}
    for p in json.loads((wyscout() / "players.json").read_text()):
        if p["wyId"] not in teams.index:
            continue
        first, middle, last, short = (
            _text(p[k]) for k in ("firstName", "middleName", "lastName", "shortName")
        )
        names = {f"{first} {last}", f"{first} {middle} {last}", "" if "." in short else short}
        areas = [(p[k] or {}).get("name") for k in ("passportArea", "birthArea")]
        out[p["wyId"]] = {
            "names": sorted(n for n in names if n.strip()),
            "born": p["birthDate"],
            "countries": sorted({_text(a) for a in areas if a}),
            "clubs": {club["wyscout", t] for t in teams[p["wyId"]]},
            "keeper": p["role"]["name"] == "Goalkeeper",
            "role": p["role"]["name"],
        }
    return out


def first_players(spells) -> dict[int, dict]:
    """The same for 2015/16. The names come from the line-ups; kept in data/first_names.json."""
    club, file = clubs(), DATA / "first_names.json"
    if not file.exists():
        from concurrent.futures import ThreadPoolExecutor

        names: dict[int, dict] = {}
        with ThreadPoolExecutor(8) as pool:
            files = pool.map(
                lambda g: statsbomb(f"lineups/{g}.json"), sorted(set(spells["game"].tolist()))
            )
            for lineups in files:
                for p in (p for team in lineups for p in team["lineup"]):
                    all_names = [n for n in (p["player_name"], p["player_nickname"]) if n]
                    country = (p.get("country") or {}).get("name")
                    names[p["player_id"]] = {"names": all_names, "country": country}
        file.write_text(json.dumps(names, ensure_ascii=False))
    names = {int(k): v for k, v in json.loads(file.read_text()).items()}
    teams = spells.groupby("player")["team"].agg(set)
    return {
        p: names[p] | {"clubs": {club["statsbomb", t] for t in some}} for p, some in teams.items()
    }


def _ask(query: str) -> list[dict]:
    url = WIKIDATA + "?" + urllib.parse.urlencode({"query": query, "format": "json"})
    rows = json.loads(fetch(url))["results"]["bindings"]
    return [{k: v["value"].rsplit("/entity/", 1)[-1] for k, v in r.items()} for r in rows]


def careers() -> list[dict]:
    """Everybody at Wikidata who was with one of the clubs and was born 1970 to 2001:
    {person, born, names: [...], spells: [[club, start, end], ...]}. Kept in data/wikidata.json."""
    file = DATA / "wikidata.json"
    if file.exists():
        return json.loads(file.read_text())
    people: dict[str, dict] = {}
    everyone = sorted(set(clubs().values()))
    for n in range(0, len(everyone), 8):
        some = " ".join("wd:" + c for c in everyone[n : n + 8])
        rows = _ask(
            f"""SELECT ?person ?born ?club ?start ?end WHERE {{
            VALUES ?club {{ {some} }} ?s ps:P54 ?club . ?person p:P54 ?s ; wdt:P569 ?born .
            FILTER(?born >= "1970-01-01"^^xsd:dateTime && ?born < "2002-01-01"^^xsd:dateTime)
            OPTIONAL {{ ?s pq:P580 ?start }} OPTIONAL {{ ?s pq:P582 ?end }} }}"""
        )
        for r in rows:
            new = {"person": r["person"], "born": r["born"][:10], "names": [], "spells": []}
            spell = [r["club"], r.get("start", "")[:10], r.get("end", "")[:10]]
            one = people.setdefault(r["person"], new)
            if spell not in one["spells"]:
                one["spells"].append(spell)
    everyone = sorted(people)
    for n in range(0, len(everyone), 200):
        some = " ".join("wd:" + p for p in everyone[n : n + 200])
        rows = _ask(
            f"""SELECT DISTINCT ?person ?name WHERE {{ VALUES ?person {{ {some} }}
            {{ ?person rdfs:label ?name }} UNION {{ ?person skos:altLabel ?name }}
            FILTER(LANG(?name) IN ("en","es","fr","de","it","pt","nl","mul")) }}"""
        )
        for r in rows:
            if r["name"] not in people[r["person"]]["names"]:
                people[r["person"]]["names"].append(r["name"])
    out = sorted(people.values(), key=lambda p: p["person"])
    file.parent.mkdir(exist_ok=True)
    file.write_text(json.dumps(out, ensure_ascii=False))
    return out
