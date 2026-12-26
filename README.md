# Football Scouting Score ML

An independent portfolio project, not a club's tool and not an employer's system or data. Not affiliated with any club,
league or data provider. No language model is needed.

## The goal

**The problem.** A club gives a player a score before it buys him, and pays for what he will do later. Nobody can see from the
score alone whether it still means something then, or whether it only describes a few good matches.

**The data and the method.** Every pass, tackle and shot of five leagues in 2015/16, and of the same leagues in 2017/18 from
another provider. Three scores and a small model are built from the first season and compared with what the same players did
two years later, inside each position, once, after a written plan.

**What I learned.** A score has to be compared with something simple first. Few minutes make any number wild, so it has to be
pulled towards the average. And a small model can do as well as a large one.

A club scores a player before it buys him. Does that score say anything about him two years later, does it survive a
change of club or league, and how sure can one be about somebody who has hardly played?

**The short answer: yes, but less than a scout would like.** Among
<!--=years/all/value/players:n-->747<!--/--> players of a test that was run once, the value of a player's actions in 2015/16
agrees with 2017/18 at a rank correlation of <!--=years/all/value/action:corr-->0.38 (0.31 to 0.44)<!--/-->. **Age and minutes**, which anybody can
look up, reach <!--=years/all/value/age and minutes:corr-->0.07 (0.01 to 0.14)<!--/-->. Even if no player had changed at all, chance would hold it to about
<!--=ceiling/value:f2-->0.45<!--/-->. Four things spoil the good news:

- **It fades where scouts need it.** For players who changed the club the correlation is
  <!--=years/any other club/value/action:f2v-->0.28<!--/-->, for those who stayed <!--=years/same club/value/action:f2v-->0.46<!--/-->. For those under 23 nothing could be shown:
  <!--=years/by age/under 23/action:corr-->0.10 (-0.07 to 0.27)<!--/-->. The same for those seen for less than 900 minutes.
- **It is not shown to be better than expected goals and assists**: <!--=years/all/value/action - expected:diff-->+0.07 (-0.01 to +0.14), not shown<!--/-->.
- **The yardstick decides who wins.** Measured by expected goals and assists in 2017/18, the action value does not beat age
  and minutes.
- **The expensive model was not needed.** A linear model on twelve numbers of a box score did as well as the value of
  <!--=data/2015//16/actions:n-->3,639,907<!--/--> actions.

**Step by step:** [walkthrough.ipynb](walkthrough.ipynb) is a lesson from the raw events to the final exam: it explores three leagues, prepares them and trains the models one after the other. Read it here, or run it with `uv run --group notebook jupyter lab walkthrough.ipynb`.

![What a score of 2015/16 says about 2017/18](docs/two-years.svg)

```mermaid
flowchart LR
  A[2015/16, five leagues<br/>StatsBomb events] --> B[Three scores<br/>goals · xG and xA · value of every action]
  B --> C[Pulled to the average<br/>by the noise that was measured]
  C --> D[Score with a range]
  E[2017/18, five leagues<br/>Wyscout events] --> F[What he was worth<br/>two years later]
  G[Who is who<br/>names, dates of birth, clubs] --> H
  D --> H[Compared once,<br/>inside the position]
  F --> H
  I[The bar:<br/>age and minutes] --> H
```

## Results

The [plan](docs/ANALYSIS_PLAN.md) was committed before anybody's 2017/18 was looked at. A quarter of the players was used to
choose and to repair, the others were scored once. Players have at least 300 minutes in 2015/16. Outfield players only,
compared inside five positions. Brackets are 95% intervals over players; "not shown" means that the interval includes zero.
More tables are in [docs/RESULTS.md](docs/RESULTS.md).

### Does the score hold for two years?

Rank correlation with the action value per 90 minutes in 2017/18, for those with 900 minutes or more there:

<!-- table main -->
| Score of 2015/16 | All 747 | Same club, 406 | Other club, same league, 225 | Other league, 116 |
| --- | ---: | ---: | ---: | ---: |
| Minutes played | 0.12 (0.05 to 0.19) | 0.14 | 0.07 | 0.13 |
| **Age and minutes**, the bar | 0.07 (0.01 to 0.14) | 0.05 | 0.10 | 0.04 |
| Strength of the team, without him | 0.25 (0.18 to 0.32) | 0.28 | 0.17 | 0.20 |
| 1. Simple: goals and assists | 0.31 (0.24 to 0.38) | 0.31 | 0.24 | 0.33 |
| 2. Expected: xG and xA, pulled | 0.31 (0.24 to 0.38) | 0.31 | 0.22 | 0.36 |
| 3. Action value, pulled | 0.38 (0.31 to 0.44) | 0.46 | 0.28 | 0.23 |
| 3. with a mild correction for team and league | 0.32 (0.25 to 0.39) | 0.40 | 0.19 | 0.27 |
| Small score of the website | 0.42 (0.36 to 0.48) | 0.46 | 0.34 | 0.37 |
| Age, minutes and action value | 0.37 (0.31 to 0.44) | 0.44 | 0.30 | 0.21 |
<!-- /table -->

The strength of his team alone, without him, already reaches <!--=years/all/value/team:corr-->0.25 (0.18 to 0.32)<!--/-->: a part of any score may simply be where
he plays. Correcting for team and league made it worse, not better, in the development group and in the test. The
league's strength was taken from four years of the Champions League.

Changing the club costs the action value <!--=years/lost by moving/other club - same club/action:diff-->-0.18 (-0.31 to -0.05)<!--/-->. Expected goals and assists lose
nothing that could be shown: <!--=years/lost by moving/other club - same club/expected:diff-->-0.00 (-0.14 to +0.13), not shown<!--/-->.

### Measured by something else

The first yardstick is built like the third score and favours it. So the same with others:

<!-- table rulers -->
| 2017/18 measured by | Age and minutes | Simple | xG and xA | Action value | Action value against the bar | against xG and xA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Action value (built like score 3) | 0.07 | 0.31 | 0.31 | 0.38 | +0.31 (+0.21 to +0.40) | +0.07 (-0.01 to +0.14), not shown |
| Expected goals and assists | 0.15 | 0.39 | 0.51 | 0.18 | +0.03 (-0.07 to +0.14), not shown | -0.33 (-0.40 to -0.26) |
| Goals and assists | 0.16 | 0.33 | 0.40 | 0.21 | +0.05 (-0.05 to +0.16), not shown | -0.19 (-0.26 to -0.11) |
| Goals while he is on the pitch, others taken out | 0.07 | 0.15 | 0.19 | 0.13 | +0.06 (-0.05 to +0.17), not shown | -0.06 (-0.14 to +0.02), not shown |
| Minutes | 0.11 | 0.07 | 0.08 | 0.02 | -0.09 (-0.18 to +0.01), not shown | -0.05 (-0.13 to +0.03), not shown |
<!-- /table -->

The yardstick decides who wins: the action value foretells itself best, and expected goals and assists foretell goals and
assists best, their own kind and the real ones. The last but one line was meant to be neutral: goals for and against while he is
on the pitch, with team-mates and opponents taken into account. It is not quite: the strength of the team alone reaches
<!--=years/all/plus_minus/team:corr-->0.27 (0.20 to 0.34)<!--/--> on it, more than any score. Expected goals and assists beat the bar there
(<!--=years/all/plus_minus/expected - age and minutes:diff-->+0.12 (+0.02 to +0.22)<!--/-->), the action value does not.

### Who will be in the top quarter?

The chance that a player is in the top quarter of his position two years later, learned from the development group. Who has
left the five leagues or hardly plays counts as "no". Of <!--=chances/players:n-->1,487<!--/--> players
<!--=chances/share:pct-->15%<!--/--> got there.

<!-- table chances -->
| Known in 2016 | AUC | Against the bar | Brier score | Got there, of the first 50 | of the first 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Minutes | 0.65 (0.61 to 0.69) | -0.02 (-0.05 to +0.01), not shown | 0.125 | 13 of 50 | 24 of 100 |
| **Age and minutes**, the bar | 0.67 (0.63 to 0.71) |  | 0.124 | 11 of 50 | 25 of 100 |
| and goals and assists | 0.73 (0.70 to 0.77) | +0.06 (+0.03 to +0.09) | 0.117 | 26 of 50 | 46 of 100 |
| and xG and xA | 0.72 (0.69 to 0.76) | +0.05 (+0.03 to +0.08) | 0.118 | 20 of 50 | 43 of 100 |
| and action value | 0.74 (0.71 to 0.78) | +0.07 (+0.05 to +0.10) | 0.116 | 19 of 50 | 42 of 100 |
| and action value, team and league corrected | 0.72 (0.69 to 0.76) | +0.05 (+0.03 to +0.07) | 0.119 | 21 of 50 | 41 of 100 |
| and the small score of the website | 0.77 (0.73 to 0.80) | +0.10 (+0.07 to +0.12) | 0.114 | 20 of 50 | 41 of 100 |
<!-- /table -->

In plain words: a list of 100 names from age and minutes holds <!--=chances/found among the first/age and minutes/100:n-->25<!--/--> who get there. With the
action value it holds <!--=chances/found among the first/age, minutes, action/100:n-->42<!--/-->, with goals and assists
<!--=chances/found among the first/age, minutes, simple/100:n-->46<!--/-->. The chances can be taken at their word: when the model said
<!--=chances/curve/7/said:pct-->39%<!--/-->, <!--=chances/curve/7/happened:pct-->38%<!--/--> got there, and the mean gap (ECE) is
<!--=chances/ece/age, minutes, action:f3-->0.022<!--/-->.

### A list for a scout

Players under 23 with 900 minutes or more, <!--=scout list/all positions/candidates:n-->153<!--/--> of them. The first twenty by each score:

<!-- table scout -->
| The first 20 by | In the top quarter two years later | 95% interval | Still a regular | Only wide players and forwards |
| --- | ---: | ---: | ---: | ---: |
| Minutes played | 4 of 20 | 1 to 9 | 13 | 5 of 20 |
| 1. Goals and assists | 7 of 20 | 3 to 12 | 18 | 7 of 20 |
| 2. xG and xA | 8 of 20 | 4 to 13 | 16 | 12 of 20 |
| 3. Action value | 7 of 20 | 3 to 11 | 17 | 10 of 20 |
| 3. with team and league corrected | 7 of 20 | 3 to 11 | 17 | 9 of 20 |
| Small score of the website | 6 of 20 | 2 to 10 | 16 | 9 of 20 |
| Drawn blindly | 4.1 of 20 |  |  | 5.0 of 20 |
<!-- /table -->

Seven or eight of twenty instead of four sounds good. Twenty names are few: the intervals include what a blind draw gives. Only
expected goals and assists among wide players and forwards stand clear of it, and that is one of many comparisons.

### How long does one have to watch?

![Minutes until a number is the player and not chance](docs/minutes.svg)

After <!--=signal, 2015//16/Passes/minutes:min-->110<!--/--> minutes half of the difference between two players' passing is real. For goals it takes
<!--=signal, 2015//16/Goals/minutes:min-->2,730<!--/--> minutes, most of a season. For goals above expectation ("a cold-blooded finisher") it takes
<!--=signal, 2015//16/Goals minus expected goals/minutes:min-->27,540<!--/-->, about eight whole seasons. The second season, from another provider, gives
nearly the same order.

So every number is pulled towards the average of the position, the more the fewer minutes were seen, and comes with a range
that should hold the truth eight times in ten. After half a season it does; after two years it is a little too wide:

<!-- table ranges -->
| Minutes seen | Held, half a season | Held, two years, chance alone | Held, two years, with real change | Width, half a season | Width, two years |
| --- | ---: | ---: | ---: | ---: | ---: |
| 300 to 900 | 83% | 69% | 78% | 0.28 | 0.30 |
| 900 to 1,800 | 78% | 78% | 88% | 0.22 | 0.26 |
| 1,800 and more | 81% | 73% | 86% | 0.17 | 0.24 |
| all | 80% | 74% | 86% | 0.24 | 0.25 |
<!-- /table -->

Pulling made the action value better at half a season
(<!--=half/value/action - action, raw:diff-->+0.09 (+0.04 to +0.14)<!--/-->). After two years its effect could not be shown.

### Who disappears?

Half of the players are no regulars in the five leagues two years later, and they are no random half:

<!-- table gone -->
| In 2015/16 | Players | Not in the five leagues | There, under 900 minutes | A regular |
| --- | ---: | ---: | ---: | ---: |
| All | 1,487 | 37% | 13% | 50% |
| minutes seen: 300 to 900 | 345 | 59% | 12% | 28% |
| minutes seen: 900 to 1800 | 449 | 41% | 15% | 44% |
| minutes seen: 1800 and more | 693 | 22% | 12% | 66% |
| age: under 23 | 246 | 24% | 17% | 59% |
| age: 23 to 28 | 743 | 31% | 13% | 56% |
| age: 29 and older | 482 | 50% | 12% | 38% |
| action score: last quarter | 373 | 39% | 13% | 48% |
| action score: third quarter | 371 | 47% | 13% | 40% |
| action score: second quarter | 373 | 37% | 14% | 49% |
| action score: first quarter | 370 | 23% | 13% | 64% |
| league: England | 304 | 32% | 14% | 54% |
| league: France | 316 | 44% | 13% | 42% |
| league: Germany | 251 | 31% | 12% | 57% |
| league: Italy | 312 | 39% | 14% | 47% |
| league: Spain | 304 | 36% | 12% | 52% |
<!-- /table -->

Weighted so that those who can be followed look like all, the action value falls from
<!--=years/all/value/action:corr-->0.38 (0.31 to 0.44)<!--/--> to <!--=who is gone/weighted to look like all/action:f2-->0.31<!--/--> and is level with expected goals and assists. If those who
are gone count as last, minutes (<!--=controls/gone as last, minutes:f2-->0.35<!--/-->) say more than the action value
(<!--=controls/those who are gone counted as last:f2-->0.23<!--/-->): who plays a lot is more likely to be still there. A table that leaves them out without a word
looks better than it is.

Who is who in the two seasons was found by names, dates of birth and clubs: <!--=audit/linked:n-->1,506<!--/--> of
<!--=audit/players of 2015//16:n-->2,640<!--/--> players were linked, <!--=audit/unsure, left out:n-->7<!--/--> were unsure and left out. For the others nobody who fits
was found in the five leagues. Of <!--=audit/pairs read:n-->100<!--/--> random pairs that were read one by one, <!--=audit/pairs wrong:n-->0<!--/--> were wrong, so at most
<!--=audit/wrong at most, 95%:pct-->4%<!--/--> are (95%). Of <!--=audit/players without a link read:n-->50<!--/--> without a link,
<!--=audit/of them there after all:n-->0<!--/--> were there after all.

### Players like him

For every player the five nearest younger ones of his position by how he plays (14 numbers, not by how well). Two years
later they are nearer to him than <!--=similar/nearer than:pct-->75%<!--/--> of the others; chance would be 50%. He himself is
nearer to his old self than <!--=similar/himself nearer than:pct-->82%<!--/-->. How somebody plays lasts.

### Two providers, two ways of counting

The same <!--=providers/matches:n-->98<!--/--> matches of 2017/18 and the World Cup 2018, written down by both:

<!-- table providers -->
| Same matches | Wyscout per StatsBomb | Order of the players agrees |
| --- | ---: | ---: |
| Minutes | 1.00 | 1.00 |
| Passes | 0.99 | 0.99 |
| Completed passes | 1.02 | 0.99 |
| Passes that gain 10 m | 1.56 | 0.89 |
| Crosses | 1.16 | 0.88 |
| Dribbles tried | 0.79 | 0.78 |
| Tackles | 0.20 | 0.26 |
| Interceptions | 2.24 | 0.62 |
| Clearances | 0.89 | 0.86 |
| Shots | 0.93 | 0.97 |
| Goals | 1.00 | 1.00 |
| Assists | 0.91 | 0.89 |
| Passes before a shot | 0.45 | 0.74 |
| Expected goals | 1.00 | 0.95 |
| Expected assists | 0.72 | 0.78 |
| Action value | 1.47 | 0.74 |
<!-- /table -->

A shot model trained on the first half of 2015/16 held for the rest of that season. In the first month of the other
provider's data the alarm rang: it expected <!--=drift/months/5/expected:n-->221<!--/--> goals and there were
<!--=drift/months/5/goals:n-->286<!--/-->. The rule is to train again when an input drifts (PSI over 0.25) or when goals and expectation are three
standard deviations apart. Trained again, it is right (<!--=drift/2017//18, odd matches/trained again/goals per expected goal:f2-->0.98<!--/--> goals for every one
expected, instead of <!--=drift/2017//18, odd matches/model of 2015//16/goals per expected goal:f2-->1.34<!--/-->). A score must never be carried from one provider to another
without that.

### With and without the Bundesliga

The provider's list of the Bundesliga 2015/16 was cut by mistake (see [the data](#data-and-licences)), so the main result again
without it:

<!-- table germany -->
|  | With Germany, 747 | Without Germany, 604 |
| --- | ---: | ---: |
| **Age and minutes**, the bar | 0.07 (0.01 to 0.14) | 0.10 (0.02 to 0.18) |
| 2. Expected: xG and xA, pulled | 0.31 (0.24 to 0.38) | 0.32 (0.24 to 0.39) |
| 3. Action value, pulled | 0.38 (0.31 to 0.44) | 0.37 (0.30 to 0.45) |
| Action value against the bar | +0.31 (+0.21 to +0.40) | +0.28 (+0.17 to +0.38) |
<!-- /table -->

### Controls

| Control | Expected | Found |
| --- | --- | --- |
| Identities shuffled between the seasons | 0 | <!--=controls/identities shuffled:corr-->0.00 (-0.07 to 0.07)<!--/--> |
| Labels of the action model shuffled, six times | AUC not above 0.5 | <!--=shuffled labels/score/value:f2-->0.47<!--/--> for scoring, <!--=shuffled labels/concede/value:f2-->0.49<!--/--> for conceding |
| An input from 2017/18 added | the leak check stops the training | found, AUC <!--=controls/leak found/rank_in_2017_18:f2-->1.00<!--/--> |
| Odd and even matches mixed instead of first and second half | looks better than it is | hardly: <!--=controls/matches mixed:corr-->0.37 (0.32 to 0.43)<!--/--> against <!--=controls/first half to second half:corr-->0.36 (0.31 to 0.42)<!--/--> |
| Minutes alone | weaker than the score | <!--=years/all/value/minutes:corr-->0.12 (0.05 to 0.19)<!--/--> |
| The team alone, without him | weaker than the score | <!--=years/all/value/team:corr-->0.25 (0.18 to 0.32)<!--/-->, and stronger on the neutral yardstick |
| Those who are gone left out | looks better than it is | <!--=controls/those who are gone left out:f2-->0.38<!--/--> instead of <!--=controls/those who are gone counted as last:f2-->0.23<!--/--> |

### Cost

<!-- table cost -->
| Score | Training, s | Rating a season, s | Size, MB |
| --- | ---: | ---: | ---: |
| 1. Goals and assists | 0 | 0.0 | under 0.1 |
| 2. xG and xA | 0 | 0.1 | under 0.1 |
| 3. Action value | 66 | 12.1 | 0.4 |
<!-- /table -->

<!--=cost/actions:n-->3,639,907<!--/--> actions of a season on four processor cores of GitHub Actions, at most <!--=cost/highest memory, GB:f1-->4.1<!--/--> GB of memory. The small
score of the website is a table of numbers and answers at once.

## Try it

```bash
uv sync && uv run scout data           # downloads both seasons, about half an hour, 5 GB pass through
uv run scout train                     # values every action, scores every player, writes web/model.json
uv run scout card "N'Golo Kanté"       # his score of 2015/16 with its range, what stands out, players like him
```

<!-- table card -->
| Card | 2015/16 |
| --- | --- |
| Player | N'Golo Kanté, 25, CM, 3,243 minutes |
| Goals added per 90 | 0.18, range 0.14 to 0.21 |
| Ahead of | 79% of the midfielders, range 55% to 89% |
| Stands out by | tackles and interceptions, clearances, dribbles |
| Younger and like him | Nemanja Radoja (23), Kevin Stewart (23), Francis Joseph Coquelin (25), Tiemoué Bakayoko (22), Dávid Ivan (21) |
<!-- /table -->

The command also says what he does little of. No low score of a named player is shown on this page.

`scout rate examples/players.csv` rates players from twelve numbers of a box score and needs no download; `scout serve`
does the same as a service at http://127.0.0.1:8000/docs. The service refuses impossible numbers, names those outside the
training data, and counts what it sees at `/monitor`. [web/](web) holds the same small model for a browser: a visitor types in
numbers, nothing leaves the page. A test holds JavaScript and Python to the same answers. Use and limits:
[model card](docs/MODEL_CARD.md).

The experiments ran on GitHub Actions (`experiments.yml`): `evals/data.py`, `evals/tune.py`, `evals/measure.py` for the
development group and once for the test, `evals/readme.py`. CI turns red when a number on this page is not the measured one.
`quality.yml` builds the scores again from the providers' data and turns red under a floor.

**Built again** from the download on another machine, the main number was <!--=rebuilt/main numbers/action:f3-->0.379<!--/--> instead of
<!--=years/all/value/action/value:f3-->0.378<!--/-->. Of <!--=rebuilt/numbers in the README:n-->628<!--/--> numbers on this page
<!--=rebuilt/of them different:n-->37<!--/--> came out differently, nearly all by one in the last digit. The last digits may depend on the processor: one
build even counted one action less out of 3.6 million.

## Decisions, and what did not work

- **The bar is age and minutes, not zero.** A score that only beats chance is no reason to pay for it.
- **Two years, not half a season.** At half a season the action value beats expected goals and assists
  (<!--=half/value/action - expected:diff-->+0.17 (+0.10 to +0.24)<!--/-->). After two years this could not be shown any more. A shorter test would have sold the model.
- **Correcting for team and league did not work.** The more was corrected, the worse the forecast. Good players are at good clubs,
  so the correction takes away a part of what it looks for.
- **Bigger models did not work.** Of five sizes the second smallest was the best at valuing actions.
- **The neutral yardstick is not neutral.** Players who are always on the pitch together cannot be told apart, so it measures the team.
- **Deep learning was not tried.** With about 2,000 players and one outcome each, the noise of the outcome is the limit, not the model.
- **Wyscout has no name for the position.** A model learned the five positions from StatsBomb's by where a player acts
  (<!--=positions/right in 2015//16, cross-validated:pct-->92%<!--/--> right) and agrees with Wyscout's rough roles in
  <!--=positions/agrees with the role that Wyscout gives:pct-->96%<!--/-->.

## Changes to the plan

All were made after the development group and before the test, and are listed with their reasons at the end of the
[plan](docs/ANALYSIS_PLAN.md): two smaller value models, no correction for team and league, a description of who cannot be
followed, a test of movers against stayers, a ceiling, six shuffles instead of one. After the test no score, setting or measure was changed.

## Limits

- One pair of seasons, <!--=years/all/value/players:n-->747<!--/--> players. Whether 2018 to 2020 would look the same is not known.
- The two seasons come from two providers who count differently (table above). Ranks inside the position soften that; they do
  not remove it. A part of what looks like a player's change may be the change of provider.
- The results by age, by position and for the lists are descriptions, not tests. There are many of them, and some will be
  luck.
- Goalkeepers are left out. Defending is seen only where it touches the ball; a defender who stands well leaves no event.
- Who left the five leagues cannot be followed. He counts as "not in the top quarter", which is not the same as "worse".
- Injuries, pay, market value and transfer fees are not in the data and not in the score.
- The converter (`socceraction`) leaves the position undefined for a handful of goalkeepers' saves for which the source gives no
  place: 21 of the 3,639,907 actions of 2015/16 (2017/18 was not counted). Goalkeepers are not scored, but the numbers can move a
  little when everything is built again. How much was not measured, nor whether it is a part of the difference under "Built
  again" above.
- Real people are behind these numbers. This page shows groups, not rankings of names, and the score is not made for
  decisions about anybody.

## Data and licences

<a href="https://statsbomb.com"><img src="web/statsbomb.png" alt="StatsBomb" width="220"></a>

- **2015/16**: [StatsBomb open data](https://github.com/statsbomb/open-data), five leagues, commit `4b73468`. Their terms
  allow research, forbid commercial use and passing the data on, and ask for the source and the logo. In May 2026 the list
  of the Bundesliga of that season was cut from 306 matches to 34 in
  [this commit](https://github.com/hudl/open-data/commit/b0bc9f22dd77c206ddedc1d742893b3bbe64baec). The matches themselves are
  still there, and the provider's reviewer apologised for it and approved [the repair](https://github.com/hudl/open-data/pull/81), which is still
  open. I take that list from the commit `b878744c829ac326f4560fbab37e084b03abe44d`, before the cut.
- **2017/18**: Pappalardo, Cintia, Rossi et al.,
  [A public data set of spatio-temporal match events in soccer competitions](https://doi.org/10.1038/s41597-019-0247-7),
  Scientific Data 6:236 (2019), events by Wyscout, [figshare](https://doi.org/10.6084/m9.figshare.c.4415000), CC BY 4.0.
  Changed here: converted to another format, valued and added up.
- **Dates of birth and clubs**: [Wikidata](https://www.wikidata.org) (CC0). **Strength of the leagues**: results of the
  Champions League from [openfootball](https://github.com/openfootball/champions-league) (CC0).
- **Methods**: the format of the actions and the idea of their value (VAEP) are by Decroos et al.
  ([paper](https://arxiv.org/abs/1802.07127), [socceraction](https://github.com/ML-KULeuven/socceraction), MIT);
  [LightGBM](https://github.com/microsoft/LightGBM) (MIT).

No row of the data, no list of players and no trained model of the full score is in this repository. The code is MIT; the
model in `web/` was learned from StatsBomb's data and is not for commercial use.
