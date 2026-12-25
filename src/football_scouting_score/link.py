"""Who in the first source is who in the second?

StatsBomb gives a name, a country and clubs, but no date of birth. Wyscout gives a date of birth.
Wikidata knows both the clubs and the date of birth, so it is the bridge:

StatsBomb 2015/16  --name, club in that season-->  Wikidata  --date of birth, name-->  Wyscout

A pair that is not certain is not used, and the player is counted as "unsure", not as gone.
"""

import re
import unicodedata

from rapidfuzz import fuzz

SURE = 85  # how alike two names have to be (0 to 100) when nothing but the club supports them
ALIKE = 60  # ... when the date of birth is the same as well
FIRST, SECOND = ("2015-07-01", "2016-06-30"), ("2017-07-01", "2018-06-30")
SPECIAL = str.maketrans(
    {"ø": "o", "ß": "ss", "ł": "l", "đ": "d", "ð": "d", "þ": "th", "ı": "i", "æ": "ae"}
)
COUNTRIES = {  # the same country under two names
    "Ivory Coast": "Côte d'Ivoire",
    "Bosnia and Herzegovina": "Bosnia-Herzegovina",
    "Congo, (Kinshasa)": "Congo DR",
    "Congo (Brazzaville)": "Congo",
    "Korea (South)": "Korea Republic",
    "Republic of Ireland": "Ireland",
    "Ireland Republic": "Ireland",
    "Macedonia, Republic of": "Macedonia FYR",
    "Cape Verde": "Cape Verde Islands",
    "United States of America": "United States",
    "Venezuela (Bolivarian Republic)": "Venezuela",
}
SMALL = {"da", "de", "di", "do", "dos", "del", "la", "van", "der", "den", "el", "al", "e", "y"}
COMMON = {"silva", "santos", "souza", "sousa", "oliveira", "junior", "jesus"}


def country(name: str | None) -> str:
    name = " ".join((name or "").split())  # some names hold a space that does not break
    return COUNTRIES.get(name, name)


def plain(name: str) -> str:
    name = unicodedata.normalize("NFKD", name.lower().translate(SPECIAL))
    name = "".join(c for c in name if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z ]", " ", name.replace("'", "").replace("-", " ")).split())


def alike(ours: list[str], theirs: list[str]) -> float:
    """The best match of any of our names with any of theirs. One word alone ("Danilo") counts
    less than two, because many people share it."""
    best = 0.0
    for a in ours:
        for b in theirs:
            words = min(len(a.split()), len(b.split()))
            score = max(fuzz.token_sort_ratio(a, b), fuzz.token_set_ratio(a, b) - 8 * (words < 2))
            best = max(best, score)
    return best


def _there(person: dict, clubs: set[str], season: tuple[str, str]) -> int:
    """2: with one of the clubs in that season, 1: with one of them at an unknown time, 0: not."""
    best = 0
    for club, start, end in person["spells"]:
        if club not in clubs:
            continue
        if not start and not end:
            best = max(best, 1)
        # Wikidata often knows only the year, written as 1 January: read it generously
        elif (start[:4] or "0") <= season[1][:4] and (end[:4] or "9") >= season[0][:4]:
            best = max(best, 2)
    return best


def at_wikidata(players: dict, people: list[dict], season, born: bool) -> dict:
    """player -> Wikidata's person. With `born` the date of birth has to be the same too."""
    by_club: dict[str, list[dict]] = {}
    for p in people:
        p.setdefault("plain", [plain(n) for n in p["names"]])
        for club in {s[0] for s in p["spells"]}:
            by_club.setdefault(club, []).append(p)
    out = {}
    for key, one in players.items():
        near = {p["person"]: p for c in one["clubs"] for p in by_club.get(c, [])}
        found = []
        for p in near.values():
            there = _there(p, one["clubs"], season)
            if not there or (born and p["born"] != one["born"]):
                continue
            score = alike(one["names"], p["plain"])
            if score >= (ALIKE if born else SURE):
                found.append((score + 5 * there, p["person"]))
        found.sort(reverse=True)
        if found and (len(found) == 1 or found[0][0] - found[1][0] >= 3):
            out[key] = found[0][1]
    return out


def link(first: dict, second: dict, people: list[dict]) -> dict:
    """first, second: player -> {names, country, clubs, born (second only)}.
    Returns player of first -> {status, other, how, born}; status: linked, unsure or gone."""
    first = {k: v | {"names": [plain(n) for n in v["names"]]} for k, v in first.items()}
    second = {k: v | {"names": [plain(n) for n in v["names"]]} for k, v in second.items()}
    by_id = {p["person"]: p for p in people}
    a = at_wikidata(first, people, FIRST, born=False)
    b = {}
    for key, person in at_wikidata(second, people, SECOND, born=True).items():
        b.setdefault(person, []).append(key)
    out = {}
    for key, one in first.items():
        person = by_id.get(a.get(key))
        born = person["born"] if person else None
        same = b.get(a.get(key), [])
        if len(same) == 1:
            out[key] = {"status": "linked", "other": same[0], "how": "same person at Wikidata"}
        else:
            out[key] = _direct(one, born, second)
        out[key]["born"] = born or second.get(out[key]["other"], {}).get("born")
    # nobody can be two people
    taken: dict = {}
    for key, r in out.items():
        if r["status"] == "linked":
            taken.setdefault(r["other"], []).append(key)
    for keys in taken.values():
        if len(keys) > 1:
            for key in keys:
                out[key] |= {"status": "unsure", "other": None, "how": "two for one"}
    return out


def same_name(ours: list[str], theirs: list[str]) -> bool:
    """Every word of the shorter name is in the longer one, and two of them say something."""
    for a in ours:
        for b in theirs:
            both = set(a.split()) & set(b.split())
            if both in (set(a.split()), set(b.split())) and len(both - SMALL - COMMON) >= 2:
                return True
    return False


def _direct(one: dict, born: str | None, second: dict) -> dict:
    """Without Wikidata's help: the name, and what else there is."""
    birthday, sure, doubt = [], [], []
    for key, other in second.items():
        if born == other["born"]:
            score = alike(one["names"], other["names"])
            if score >= ALIKE:
                birthday.append((score, key))
            continue
        full = same_name(one["names"], other["names"])
        club = bool(one["clubs"] & other["clubs"])
        home = country(one["country"]) in {country(c) for c in other["countries"]}
        if born is None:
            if full and (club or home):
                sure.append(key)
            elif (club or home) and alike(one["names"], other["names"]) >= SURE:
                doubt.append(key)
        elif full and abs(int(born[:4]) - int(other["born"][:4])) <= 1:
            # for many a player the two sources differ in the day or in the month
            dates = zip(born.split("-"), other["born"].split("-"), strict=True)
            digits = sum(x == y for x, y in dates)
            (sure if club or home or digits == 2 else doubt).append(key)
    birthday.sort(reverse=True)
    if birthday and (len(birthday) == 1 or birthday[0][0] - birthday[1][0] >= 5):
        return {"status": "linked", "other": birthday[0][1], "how": "name and date of birth"}
    if len(sure) == 1 and not birthday:
        return {"status": "linked", "other": sure[0], "how": "full name and club or country"}
    if birthday or sure or doubt:
        return {"status": "unsure", "other": None, "how": "more than one, or not proven"}
    return {"status": "gone", "other": None, "how": "nobody who fits"}
