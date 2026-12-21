# Step 1: Foundation

## The problem

Each game has two numbers to predict: home points and away points. This is
**regression** (predicting quantities). The margin, total and winner all
follow from those two numbers.

## The data

`data.py` downloads one table with a row per game since 1999: teams, scores,
rest days, stadium, weather, quarterbacks, coaches and betting lines. The file
is not stored in git, because the code can fetch it again at any time.

Cleaning does two things:

- **Joins up relocated teams.** Oakland becomes Las Vegas, San Diego becomes
  the LA Chargers and St. Louis becomes the LA Rams.
- **Drops `result`, `total` and `overtime`.** They are only known after the
  game, so a model that saw them would be reading the answer.

## The split

| Set | Seasons | Games | Use |
|---|---|---|---|
| Train | 1999-2021 | 6,137 | The model learns from these |
| Validation | 2022-2025 | 1,139 | Compare ideas and features |
| Test | 2026 (ends early 2027) | grows weekly | Final check, used once |

The split follows time because real predictions do. A random split would let
the model learn from later games in a season and then "predict" earlier ones.

## Data leakage

Leakage means using information that was not available before kickoff. It
produces great results that vanish on real games. The rule for every feature:

> Could I have known this number before kickoff?

`recent_form` uses `shift(1)` so a game never counts toward its own average.
A test changes a game's score and confirms its features stay the same.

Two columns already in the data need care. `temp` and `wind` are recorded
game conditions, where a real prediction would only have a forecast. The
betting lines are only final close to kickoff.

## The baselines

- **League average:** the same score every time. The floor.
- **Recent team form:** points scored and allowed over each team's last 10
  games, plus home advantage.
- **Betting line:** the score implied by the spread and over/under. If the
  home team is favored by 3 with a total of 45, that is 24-21.

## Reading the results

The main measure is **mean absolute error**: how many points a prediction
misses by, on average, per team.

The betting line misses each team's score by 7.15 points. Always guessing the
league average misses by 7.71. That narrow gap shows how random single games
are. Exact scores are hit well under 1% of the time by every baseline.

A realistic goal is to beat recent form (7.41) and get close to 7.15.
