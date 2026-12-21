import numpy as np
import pandas as pd

from nfl_scores import live
from nfl_scores.model import make_model


def test_saved_weights_match_the_trained_model():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc"))
    x.iloc[::7, 1] = np.nan
    y = 20 + 3 * x["a"] + rng.normal(size=200)
    pipe, _ = make_model("ridge")
    pipe.fit(x, y)
    imputer, scaler, ridge = (step for _, step in pipe.steps)
    saved = {"intercept": ridge.intercept_, "features": {
        f: {"fill": a, "mean": b, "scale": c, "weight": d} for f, a, b, c, d in
        zip(x, imputer.statistics_, scaler.mean_, scaler.scale_, ridge.coef_)}}
    np.testing.assert_allclose(live.score(saved, x), pipe.predict(x))


def test_forecast_rules():
    rows = pd.DataFrame({"game_id": ["a", "a", "b"], "wind": [np.nan, np.nan, 0.0],
                         "precip": np.nan, "cold": np.nan, "hot": np.nan})
    forecast = pd.DataFrame({"game_id": ["a"], "period": ["night"], "high_f": [30.0],
                             "low_f": [20.0], "max_gust_mph": [30], "precip_chance": [60]})
    out = live.apply_forecasts(rows, forecast)
    assert out["wind"].tolist() == [15, 15, 0]
    assert out.loc[0, "precip"] == 1
    assert out.loc[0, "cold"] == 7


def test_kickoff_is_converted_from_eastern_to_pacific():
    games = pd.DataFrame({"gameday": pd.to_datetime(["2026-12-24"]), "gametime": ["20:15"]})
    assert str(live.kickoffs(games).iloc[0]) == "2026-12-24 17:15:00-08:00"
