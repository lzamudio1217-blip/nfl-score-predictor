# NFL Score Predictor

Predicting the final score of NFL games (both teams' points) with machine learning.

**Status:** data pipeline and baselines are done. Feature engineering is next.

## Scoreboard

Validation seasons 2022-2024, 854 games. For every column except the last two, lower is better.

| Prediction | Points off per team | Margin error | Total error | Winner % | Exact score % |
|---|---|---|---|---|---|
| League average | 7.65 | 10.60 | 10.60 | 56.0 | 0.23 |
| Recent team form | 7.37 | 9.96 | 10.49 | 61.9 | 0.23 |
| Betting line | 7.11 | 9.49 | 10.11 | 68.1 | 0.12 |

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
