# Step 2: Features

A **feature** is one number the model can use, known before kickoff.

## Table layout

There are two rows per game, one per team. Each asks: *how many points will
this team score against this opponent?* So a row pairs the team's offense with
the opponent's defense. This also doubles the training examples.

## Where each feature comes from

| Requested feature | Column(s) | How it is made |
|---|---|---|
| Closing spread, total | `spread`, `total` | Games table, spread seen from this team's side |
| Elo differential | `elo_diff` | Rating updated after every game |
| Offseason-regressed Elo | `elo_open_diff` | Rating at the season opener, after moving 1/3 back to 1500 |
| EPA per play, offense and defense | `off_epa`, `opp_def_epa` | Play-by-play |
| Dropback EPA | `off_pass_epa`, `opp_def_pass_epa` | Passes, sacks and scrambles |
| Rush EPA | `off_rush_epa`, `opp_def_rush_epa` | Designed runs |
| Success rate | `off_success`, `opp_def_success` | Share of plays with positive EPA |
| Point differential | `margin_diff` | Team minus opponent |
| Points scored, allowed | `points_for`, `opp_points_allowed` | Per game |
| Net yards per play | `net_ypp_diff` | Offense minus defense allowed, team minus opponent |
| Third downs | `net_third_down_diff` | Same pattern |
| Red-zone touchdowns | `off_red_zone`, `opp_def_red_zone` | Touchdowns per trip inside the 20 |
| Sack rate | `net_sack_diff` | Sacks made minus sacks taken, per dropback |
| Turnovers | `net_turnover_diff` | Takeaways minus giveaways, smoothed harder |
| Home or neutral | `home_field` | 1 home, -1 away, 0 neutral |
| Rest | `rest_diff` | Days |
| Post-bye | `off_bye`, `opp_off_bye` | 13 or more days of rest |
| Travel, time zones | `travel_miles`, `opp_travel_miles`, `tz_shift` | Stadium coordinates |
| Weather | `wind`, `precip`, `cold`, `hot` | Zero indoors |

**EPA** (expected points added) measures how much a play changed the points a
team should expect to score. Gaining 5 yards on 3rd and 4 is worth far more
than gaining 5 on 3rd and 15, and EPA captures that.

## Weighted averages

Recent games matter more, so averages use a **half-life of 8 games**: a game
8 weeks back counts half as much as the latest one. Turnovers use 20, because
they are mostly luck. Rates divide total by total, so a game with three
red-zone trips counts more than a game with one.

## Preventing leakage

- Every average uses `shift(1)`, which removes the current game.
- Elo is recorded before the game's result updates it.
- A test changes later results and checks that earlier rows do not move.

## Data problems found

- Eight neutral-site games in 2025-2026 were listed at the home team's own
  stadium. `VENUE_FIXES` corrects them for travel. Weather is not affected.
- A few wind readings are impossible (71 mph), so wind is capped at 35.
- Rain and snow are read from a text description that is mostly missing for
  outdoor games in 1999 and 2000.
- Three early games have no play-by-play. The averages skip them.

## Known limitation

Past wind and temperature are what was recorded at the game, not the forecast. Before a
real game we only have a forecast, so the weather features look slightly
better here than they will live.
