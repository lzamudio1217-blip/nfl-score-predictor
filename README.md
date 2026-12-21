# NFL Score Predictor

Predicting the final score of NFL games (both teams' points) with machine learning.

**Status:** 25 requested features and a first model are done. Next: improving the model, then live 2026 predictions.

## Scoreboard

Validation seasons 2022-2025, 1,139 games. For every column except the last two, lower is better.

| Prediction | Points off per team | Margin error | Total error | Winner % | Exact score % |
|---|---|---|---|---|---|
| League average | 7.71 | 10.70 | 10.71 | 55.4 | 0.26 |
| Recent team form | 7.41 | 10.01 | 10.53 | 62.2 | 0.18 |
| Betting line | 7.15 | 9.54 | 10.19 | 67.5 | 0.09 |
| Ridge, no betting lines | 7.30 | 9.89 | 10.41 | 63.1 | 0.26 |
| Ridge, all features | 7.15 | 9.56 | 10.19 | 67.4 | 0.26 |
| Trees, no betting lines | 7.34 | 9.93 | 10.43 | 64.6 | 0.18 |
| Trees, all features | 7.17 | 9.60 | 10.27 | 67.6 | 0.53 |

## Setup

```bash
git clone https://github.com/lzamudio1217-blip/nfl-score-predictor.git
cd nfl-score-predictor
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m nfl_scores.data        # download the games
python -m nfl_scores.pbp         # download play-by-play (about 530 MB)
python -m nfl_scores.features    # build the feature table
python -m nfl_scores.baselines   # score the baselines
python -m nfl_scores.model       # train and compare the models
pytest                           # run the tests
```

Requires Python 3.11 or newer.

## Layout

| Path | Purpose |
|---|---|
| `src/nfl_scores/data.py` | Download, clean and split the games |
| `src/nfl_scores/pbp.py` | Turn play-by-play into totals per team per game |
| `src/nfl_scores/elo.py` | Elo ratings |
| `src/nfl_scores/stadiums.py` | Stadium locations, distance and time zones |
| `src/nfl_scores/features.py` | Build the model's input table |
| `src/nfl_scores/model.py` | Train and compare models |
| `src/nfl_scores/baselines.py` | Simple predictions a model has to beat |
| `src/nfl_scores/evaluate.py` | Scoring used for every prediction |
| `tests/` | Checks, including one for data leakage |
| `docs/` | Explanation of each step |

## Steps

1. [Foundation: data, splits and baselines](docs/01-foundation.md)
2. [Features](docs/02-features.md)
3. [First model](docs/03-first-model.md)

## Data

Game data comes from [nflverse](https://github.com/nflverse/nflverse-data).
