# Model card

**What it is.** A score for outfield players, in goals added per 90 minutes compared with an average player of the same
position, always with a range. The full score values every action of a season with two LightGBM models (chance to score,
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
| Rank correlation inside the position | <!--=years/all/value/action:corr-->?<!--/--> | <!--=years/all/value/box score:corr-->?<!--/--> |
| AUC for the top quarter, with age and minutes | <!--=chances//auc/age, minutes, action:corr-->?<!--/--> | <!--=chances//auc/age, minutes, box score:corr-->?<!--/--> |
| Calibration error (ECE), 8 groups | <!--=chances/ece/age, minutes, action:f3-->?<!--/--> | <!--=chances/ece/age, minutes, box score:f3-->?<!--/--> |

Age and minutes alone, without any score, reach an AUC of <!--=chances//auc/age and minutes:corr-->?<!--/-->.

**Groups.** The score is not equally good everywhere:

<!-- table groups -->
<!-- /table -->

**Known weaknesses.**

- Goalkeepers are not rated. Defending is seen only where it touches the ball; good positioning leaves no event.
- A player with 300 minutes gets a score close to the average of his position. That is meant: little is known about him.
- The small score does not see where on the pitch something happened, and says so with a wider range.
- One pair of seasons. Whether another pair would look the same is not known.

**Watching it.** The shot model rings when its inputs move (PSI over 0.25) or when goals and expectation are further apart
than three standard deviations. The service counts what it has rated at `/monitor`: a quarter of many players should fall
into each quarter of the scale, and if not, somebody counts passes in another way than the model learned.
