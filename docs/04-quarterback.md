# Step 4: The quarterback

Until now the model only knew how a **team** had passed the ball recently. If
the starter got hurt, it kept using his numbers for the backup.

## The rating

`quarterback.py` gives each quarterback a rating that follows him between
teams: his average EPA per dropback in earlier games. Recent games count more,
with a half-life of 32 of his own games.

**Small samples are pulled toward a newcomer's level.** A backup with one
great game is probably not the best quarterback in the league. Everyone starts
with 400 pretend dropbacks at -0.07 EPA, the typical level of newcomers in the
training seasons. Real dropbacks gradually outweigh them. This is called
**shrinkage**.

## The features

| Column | Meaning |
|---|---|
| `qb_rating` | Rating of this game's starter |
| `qb_change` | Starter's rating minus the team's recent starters |
| `opp_qb_rating`, `opp_qb_change` | The same for the opponent |

Both settings were tuned with folds inside 1999-2021. Every combination tried
beat having no quarterback features, so the result does not hinge on them.

## Results on 2022-2025

Ridge without betting lines, points off per team:

| Games | Before | After | Gain (95% range) |
|---|---|---|---|
| All 1,139 | 7.300 | 7.250 | +0.050 (+0.007 to +0.093) |
| 267 with a new starter | 7.381 | 7.255 | +0.126 (+0.004 to +0.256) |
| 872 with the same starters | 7.275 | 7.249 | +0.027 (-0.015 to +0.069) |

"New starter" means either team started a different quarterback than in its
previous game.

With betting lines included, the change is -0.007 (-0.024 to +0.010), so no
measurable difference. The line already accounts for who is starting.

## For live predictions

Past games use the quarterback who actually started. For upcoming games the
data lists an expected starter, which can change until shortly before kickoff.
When none is listed yet, the code assumes the last starter keeps the job.
