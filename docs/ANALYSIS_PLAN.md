# Analysis plan

Written and committed before anybody's 2017/18 was compared with a score. What was looked at until then: names, dates of
birth, clubs and line-ups (to find out who is who in the two sources) and four matches of 2015/16 (to see whether the
conversion works). Changes after this commit are listed at the end, with their reason.

## Question

A club gives a player a score before it buys him. Does that score say anything about him two years later, does it still
hold when he changes the club or the league, and how sure can one be about somebody who has hardly played? The bar is
low on purpose: **age and minutes played**, which anybody can look up.

## Data and time

| | Season | Provider | Used for |
| --- | --- | --- | --- |
| Known | 2015/16, five leagues | StatsBomb | everything that is learned |
| Later | 2017/18, five leagues | Wyscout | what is predicted |

Two horizons:

- **Half a season**: known until the middle of 2015/16 (every league is cut at the date of its middle match), predicted for
  the rest of it. At least 300 minutes before, 450 after.
- **Two years**: known 2015/16, predicted 2017/18. At least 300 minutes in 2015/16. A *regular* has 900 minutes or more
  in 2017/18. Who does not is not dropped: he counts as "not in the top quarter".

Goalkeepers are left out. Outfield players have one of five positions: centre back, full back, central midfielder, wide or
attacking midfielder, centre forward. Every comparison is inside the position.

**Players are split once, by their number**: a quarter is the development group. Its 2017/18 may be looked at, to choose the
correction for team and league and to fit the chance of being in the top quarter. The other three quarters are the test.
They are scored once.

## The scores

1. *Simple*: goals and assists per 90 minutes.
2. *Expected*: expected goals and expected assists per 90, with a shot model of my own, pulled towards the average of the
   position by the noise that was measured.
3. *Action*: the value of every pass, carry, dribble, tackle and shot, that is how much it changed the chance to score or to
   concede within ten actions (VAEP, gradient boosting). It is taken apart into five parts and each part is pulled by its own
   noise. Then again with a correction for team and league.

For comparison: minutes; age and minutes; the strength of the team without the player; every score without the pulling; a
small score from twelve numbers of a box score, which is the one on the website.

Every match is valued by a model that has not seen it. The first half of 2015/16 is valued by models that were trained on
the first half alone.

## What "later" is measured by

Main: the action value per 90 in 2017/18, by models trained on Wyscout's data. This yardstick is built like score 3 and
may favour it, so everything is repeated with expected goals and assists, with goals and assists, with minutes, and with
one that belongs to none of the scores: goals for and against while the player was on the pitch, with team-mates and
opponents taken into account.

## Measures

- Spearman's correlation inside the positions, for all, for those who stayed, for those who changed the club inside the
  league and for those who changed the league.
- Top quarter two years later: AUC, Brier score, calibration, and how many of the first 20, 50 and 100 are there.
- The scout's question: of the first 20 players under 23 with 900 minutes or more, how many are in the top quarter of their
  position two years later? For every score.
- Ranges: how often does an 80% range hold the truth, by minutes seen?
- Signal and noise: after how many minutes is half of the difference between two players real, for nineteen numbers.
- Similar players: five younger ones; are they still near two years later?

**Main numbers**: Spearman of *action* against *age and minutes* and against *expected*, two years, all regulars of the test
group; and the AUC for the top quarter with and without the score.

Tests: bootstrap over players, 2,000 times, paired. A difference whose 95% interval includes zero is written as "not
shown". There are many comparisons on this page; only the main numbers are a test, the others are a description.

## Controls

- Identities shuffled between the seasons: the correlation has to be zero.
- Labels shuffled in the value model: AUC near 0.5.
- An input from the future is added: the leak check has to find it.
- The order of time broken (odd against even matches of one season): how much better does the score look?
- Those who are gone left out in silence: how much better does it look?
- Minutes alone, and the team alone: how much of the score is the coach's choice, and how much the team?

## What would change my mind

If *action* does not beat *age and minutes*, the first line of the README says so. If it does not beat *expected*, the
expensive model was not worth it, and that is said as well.

## Changes, made after the development group was measured and before the test

- **Two smaller value models were tried as well.** The smallest of the three in the plan was the best on the first half of
  2015/16, so the best one could have been smaller still. It was: 200 trees with 8 leaves.
- **No correction for team and league.** On the 118 players of the development group who changed the club, every correction
  made the forecast worse, and the larger it was the worse. The score has none. A mild one is shown next to it.
- **Who cannot be followed** is described by minutes, age, league and score, and the main result is given once more with those
  who can be followed weighted to look like all. If the missing are not a random sample, the result could be shifted.
- **Movers against stayers** get a difference with an interval, not only two numbers next to each other.
- **A ceiling** is given: the correlation that chance would leave if nobody changed between the seasons.
- **The labels are shuffled six times, not once.** A model that learned from noise points somewhere, so a single AUC (0.46 and
  0.51 in the development run) says little.

The development group's results are in `evals/results/development.json`. Nothing else was changed because of them.
