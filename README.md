# NFL Score Predictor

Predicting the final score of NFL games (both teams' points) with machine learning.

**Status:** data pipeline and baselines are done. Feature engineering is next.

## Scoreboard

Validation seasons 2022-2025, 1,139 games. For every column except the last two, lower is better.

| Prediction | Points off per team | Margin error | Total error | Winner % | Exact score % |
|---|---|---|---|---|---|
| League average | 7.71 | 10.70 | 10.71 | 55.4 | 0.26 |
| Recent team form | 7.41 | 10.01 | 10.53 | 62.2 | 0.18 |
| Betting line | 7.15 | 9.54 | 10.19 | 67.5 | 0.09 |

## Setup

```bash
git clone https://github.com/lzamudio1217-blip/nfl-score-predictor.git
cd nfl-score-predictor
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m nfl_scores.data        # download the data
python -m nfl_scores.baselines   # reproduce the scoreboard
pytest                           # run the tests
```

Requires Python 3.11 or newer.

## Layout

| Path | Purpose |
|---|---|
| `src/nfl_scores/data.py` | Download, clean and split the games |
| `src/nfl_scores/baselines.py` | Simple predictions a model has to beat |
| `src/nfl_scores/evaluate.py` | Scoring used for every prediction |
| `tests/` | Checks, including one for data leakage |
| `docs/` | Explanation of each step |

## Steps

1. [Foundation: data, splits and baselines](docs/01-foundation.md)

## Data

Game data comes from [nflverse](https://github.com/nflverse/nflverse-data).
