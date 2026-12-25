// Runs web/model.json in the browser. No libraries, no network, nothing that is typed is sent anywhere.
// Data: StatsBomb open data (2015/16) and Wyscout (2017/18, CC BY 4.0). Not for commercial use.
// The page that shows this has to name StatsBomb and show its logo (web/statsbomb.png).
//
// predict(model, one) returns, as src/football_scouting_score/boxscore.py does,
//   value, low, high             goals added per 90 minutes, and the range that should hold it 8 times in 10
//   rank, rank_low, rank_high    the same as a place among the players of his position, 0 to 1
//   chance                       to be in the top quarter of his position in one of the five leagues in two years
//   chance_without_score         the same, from age and minutes alone
//   trust                        for every number: how much of it is him (1) and how much is chance (0)
//   outside                      names of the numbers that lie outside anything the model has seen
// one = {place: "CB"|"FB"|"CM"|"AM"|"CF", age, minutes, and a season total for every key of model.names}

const EIGHTY = 1.2816;

export function predict(model, one) {
  const place = model.places[one.place];
  let total = place.intercept;
  let doubt = place.unexplained;
  const trust = {};
  for (const [name, weight] of Object.entries(place.weights)) {
    const n = place.numbers[name];
    const part = n.signal > 0 ? n.signal / (n.signal + n.noise / one.minutes) : 0;
    const guess = n.mean + part * ((one[name] / one.minutes) * 90 - n.mean);
    total += weight * guess;
    doubt += weight ** 2 * n.signal * (1 - part);
    trust[name] = part;
  }
  const spread = EIGHTY * Math.sqrt(doubt);

  const rank = (v) => {
    const r = place.ranks;
    const i = r.filter((x) => x <= v).length;
    if (i === 0) return 0;
    if (i === r.length) return 1;
    return (i - 1 + (v - r[i - 1]) / (r[i] - r[i - 1])) / (r.length - 1);
  };

  const age = (one.age - 25) / 4;
  const x = { age, age2: age ** 2, minutes: Math.log(one.minutes / 1500) };
  const chance = (b, more) => {
    const all = Object.entries({ ...x, ...more });
    return 1 / (1 + Math.exp(-(b.intercept + all.reduce((z, [k, v]) => z + b[k] * v, 0))));
  };

  return {
    value: total,
    low: total - spread,
    high: total + spread,
    rank: rank(total),
    rank_low: rank(total - spread),
    rank_high: rank(total + spread),
    chance: chance(model.chance, { score: rank(total) - 0.5 }),
    chance_without_score: chance(model["chance without score"], {}),
    trust,
    outside: Object.keys(model.limits).filter((k) => one[k] < model.limits[k][0] || one[k] > model.limits[k][1]),
  };
}
