# Model card

**What it is.** A score for outfield players, in goals added per 90 minutes, always with a range and with
his place among the players of his position. The full score values every action of a season with two LightGBM models (chance to score,
chance to concede). The small score, in the service and in `web/`, is a linear model for each position on twelve numbers of
a box score.

**For.** Learning, and seeing how much of a scouting score is the player and how much is chance. **Not for** decisions
about real people, transfers, contracts or bets, and not for commercial use: the terms of StatsBomb's open data do not
allow it.

**Learned from.** 2015/16, five leagues, StatsBomb open data. The chance of being in the top quarter two years later was
learned from a quarter of the players, with 2017/18 from the Wyscout open data.

**Tested on.** The other three quarters of the players, once.

| Two years later | Full score | Small score |
| --- | ---: | ---: |
| Rank correlation inside the position | <!--=years/all/value/action:corr-->0.38 (0.31 to 0.44)<!--/--> | <!--=years/all/value/box score:corr-->0.42 (0.36 to 0.48)<!--/--> |
| AUC for the top quarter, with age and minutes | <!--=chances/auc//age, minutes, action:corr-->0.74 (0.71 to 0.78)<!--/--> | <!--=chances/auc//age, minutes, box score:corr-->0.77 (0.73 to 0.80)<!--/--> |
| Calibration error (ECE), 8 groups | <!--=chances/ece/age, minutes, action:f3-->0.022<!--/--> | <!--=chances/ece/age, minutes, box score:f3-->0.023<!--/--> |

Age and minutes alone, without any score, reach an AUC of <!--=chances/auc//age and minutes:corr-->0.67 (0.63 to 0.71)<!--/-->.

**The range of the small score** should hold eight times in ten. Checked inside 2015/16, on players the model had not seen:
<!--=small/all/inside:pct-->84%<!--/--> of <!--=small/all/players:n-->1,288<!--/-->, between <!--=small/CF/inside:pct-->82%<!--/--> for centre forwards and
<!--=small/AM/inside:pct-->84%<!--/--> for attacking midfielders. The range of the full score is in the [README](../README.md#how-long-does-one-have-to-watch).

**Groups.** The score is not equally good everywhere:

<!-- table groups -->
| Group | Players | Age and minutes | xG and xA | Action value |
| --- | ---: | ---: | ---: | ---: |
| position: CB | 148 | 0.05 (-0.11 to 0.21) | 0.06 (-0.09 to 0.22) | 0.33 (0.16 to 0.48) |
| position: FB | 156 | -0.03 (-0.19 to 0.13) | 0.35 (0.21 to 0.48) | 0.34 (0.20 to 0.48) |
| position: CM | 171 | -0.03 (-0.18 to 0.12) | 0.39 (0.25 to 0.52) | 0.52 (0.39 to 0.63) |
| position: AM | 180 | 0.25 (0.11 to 0.38) | 0.41 (0.28 to 0.53) | 0.32 (0.19 to 0.46) |
| position: CF | 92 | 0.13 (-0.07 to 0.32) | 0.31 (0.11 to 0.49) | 0.36 (0.15 to 0.53) |
| age: under 23 | 146 | 0.12 (-0.04 to 0.28) | 0.25 (0.10 to 0.39) | 0.10 (-0.07 to 0.27) |
| age: 23 to 28 | 418 | 0.13 (0.03 to 0.22) | 0.33 (0.24 to 0.42) | 0.41 (0.32 to 0.50) |
| age: 29 and older | 183 | 0.15 (0.00 to 0.29) | 0.31 (0.17 to 0.43) | 0.47 (0.35 to 0.59) |
| minutes seen: 300 to 900 | 97 | 0.04 (-0.17 to 0.24) | 0.09 (-0.07 to 0.29) | -0.07 (-0.27 to 0.13) |
| minutes seen: 900 to 1800 | 196 | 0.04 (-0.09 to 0.16) | 0.31 (0.19 to 0.43) | 0.37 (0.23 to 0.49) |
| minutes seen: 1800 and more | 454 | 0.08 (-0.01 to 0.17) | 0.33 (0.24 to 0.42) | 0.43 (0.34 to 0.51) |
| league: England | 164 | 0.10 (-0.06 to 0.25) | 0.37 (0.23 to 0.50) | 0.46 (0.33 to 0.58) |
| league: France | 134 | 0.09 (-0.08 to 0.27) | 0.39 (0.22 to 0.53) | 0.30 (0.11 to 0.47) |
| league: Germany | 143 | 0.01 (-0.15 to 0.17) | 0.21 (0.05 to 0.37) | 0.38 (0.22 to 0.52) |
| league: Italy | 147 | -0.04 (-0.20 to 0.11) | 0.09 (-0.08 to 0.24) | 0.23 (0.06 to 0.38) |
| league: Spain | 159 | 0.26 (0.12 to 0.41) | 0.37 (0.23 to 0.50) | 0.46 (0.32 to 0.58) |
<!-- /table -->

**Known weaknesses.**

- Goalkeepers are not rated. Defending is seen only where it touches the ball; good positioning leaves no event.
- A player with 300 minutes gets a score close to the average of his position. That is meant: little is known about him.
- The small score does not see where on the pitch something happened, and says so with a wider range. For centre forwards the
  range covers nearly the whole scale: twelve numbers of a box score say little about what a forward adds.
- It learned from 2015/16 of the same players that it was tested on, but not from their 2017/18.
- One pair of seasons. Whether another pair would look the same is not known.

**Watching it.** The shot model rings when its inputs move (PSI over 0.25) or when goals and expectation are further apart
than three standard deviations. The service counts what it has rated at `/monitor`: a quarter of many players should fall
into each quarter of the scale, and if not, somebody counts passes in another way than the model learned.
