# Time-dependent, context-aware Halo Elo (non-Bayesian)

This is a runnable replacement for the Bayesian model in `time_dep_bayesian v3(2).ipynb`. The original notebook's **data parquet was not attached**, so no results presented here were fitted to your Discord games. The accompanying synthetic-data test is an implementation check only.

## Install and run

From a terminal in the folder containing `halo_context_elo.py` and your data:

```bash
python -m pip install numpy pandas pyarrow torch matplotlib jupyter

# Chronological training (earliest 80% series), evaluation on the last 20%:
python halo_context_elo.py --input bigger_player_games.parquet --aliases account_aliases.csv --steps 900

# Refit the final approved configuration using all available series:
python halo_context_elo.py --input bigger_player_games.parquet --aliases account_aliases.csv --final-fit --steps 1200

# Or use halo_context_elo.ipynb to configure and run interactively.
```

The alias CSV is optional. Without it, original Xbox XUIDs are used. As in your original notebook, one known bad series is excluded; mode-name aliases match the original script. `.csv` inputs are supported for testing.

### Main outputs (`halo_context_results/`)

| File | Contents |
| --- | --- |
| `model.pt` | Fitted model parameters, mode/player vocabulary, training feature statistics, and final per-player skill states. |
| `validation_game_updates.csv` | **Truly prospective held-out** pregame probabilities, Elo deltas, outcome/statistical contributions, teammate/opponent means & standard deviations, and player statistics. |
| `validation_metrics.json` | Holdout win log-loss/Brier and fractions of wins/losses producing positive Elo changes. |
| `validation_leaderboard.csv` | Last updated ratings after replaying held-out games. |
| `production_leaderboard.csv` | Fitted last-series ratings when `--final-fit` is used; **in-sample**, not a prospective backtest. |
| `fitted_series_skill_history.csv` | In-sample, smoothed player-series skill values. These can incorporate information from other training games; **not** prospective per-game Elo updates. |
| `learned_context_coefficients.csv` | Learned unconstrained relationships between rating context and every statistical feature. A negative `SelfMinusOpp, AvgLife` coefficient is allowed. |
| `mode_baselines_standardized.csv` | Mode-specific intercepts for the six modeled statistical variables. They use **training-standardized log/arc-sine units**, not raw KPM/etc. |
| `residual_covariance.csv` | Learned 6×6 covariance for transformed telemetry. |

## Specification

**Skill:** Each player has a time-dependent rating in latent units (100 Elo points per unit, center 1500). Training uses a learnable state for each player-series, penalized for large changes over short time gaps. The initial skill state has a mild regularization penalty. The win equation uses the standard Elo factor `log(10)/400` on **team mean Elo**, not team rating sums. An optional coefficient can learn the effect of full-team variance on winning (`--learn-win-variance`), disabled by default until held-out evidence supports it.

**Individual telemetry contexts:** Each statistical observation conditions on:
1. Player Elo minus opponent mean Elo.
2. Mean Elo of *other* teammates minus opponent mean Elo.
3. SD of *other* teammates' Elo.
4. SD of all opponents' Elo.

These are participation-weighted. The output includes the actual means/SDs in Elo units. Regressor coefficients can be positive or negative. Two interaction terms allow an individual skill gap to interact with teammate advantage or opponent dispersion.

**Modes:** Each game mode has its own baseline statistical means. Regression slopes are shared across modes initially, to reduce overfitting. Unknown mode labels are preserved; an unobserved training mode uses the global baseline initialization (but is untrained), so inspect the mode audit.

**Statistics:** Six jointly modeled (transform-standardized) quantities: `KPM`, `APM`, `DPM`, `damage dealt per life`, `average lifetime`, and `objective share`. The seventh requested metric, `damage efficiency = damage dealt/(kills+assists)`, is derived exactly from KPM/APM/DPM when denominator is nonzero. It is recorded in the outputs but not included as an independent likelihood factor, avoiding artificial double-counting. Deaths per minute is not used. The joint *multivariate Student-t likelihood* (fixed 6 degrees of freedom) provides covariance-aware robust fitting without imposing a good/bad sign on a stat. It is a frequentist loss, not Bayesian inference.

**Objective-share limitation:** This version defines a player's objective contribution as `ObjectiveTimeSeconds / sum(ObjectiveTimeSeconds for own team)` for objective modes. It is **only a proxy** for actual objective scoring: time doesn't capture flag caps, bomb plants, etc. When the source has no team objective time, the objective dimension is marginalized out. Slayer ignores the objective dimension. Upgrade this if you have meaningful mode-specific objective scores.

**Win priority and loss gains:** Training jointly minimizes weighted win likelihood, telemetry likelihood, time smoothness, and regularization. During held-out game replay, a rating changes according to the gradient of the team's win evidence plus the gradient of **only that player's own statistical evidence**, with teammate/opponent context held fixed at the pregame ratings. The statistical gradient is rescaled using *training-only median absolute win/statistical gradient magnitudes*. Thus typical win evidence receives more weight (`online_telemetry_weight=0.8` by default), but above-expectation performances after losses can still gain Elo. There is no hand-built performance score and no win requirement. A large `max_update_elo=60` acts only as a per-game numerical safeguard, not a gate requiring wins. Monitor how often the safeguard is triggered.

## Tuning

Important CLI flags:

- `--outcome-weight` (default 1.5): effect of match-result likelihood during joint offline fitting.
- `--telemetry-weight` (default 1.0): effect of telemetry likelihood during fitting.
- `--time-weight` (default 0.12): degree of temporal smoothness.
- `--online-outcome-weight` (default 1.0): effect of outcome evidence on prospective Elo changes.
- `--online-telemetry-weight` (default 0.8): relative effect of normalized statistical evidence on prospective Elo changes. **Increase if strong performances in losses are not sufficiently rewarded**, but select via held-out validation rather than by forcing a fixed gain frequency.
- `--online-lr` (default 1.5): controls magnitude of Elo changes.
- `--max-update-elo` (default 60): emergency per-game update clip.
- `--learn-win-variance`: permit extra team SD effect on outcome; validate its usefulness.

The default settings are *starting points*, not a calibrated rating standard. Evaluate Brier score, outcome log-loss, ranking stability, post-loss Elo gains, and correlation with next-game results. Tune hyperparameters on an earlier validation window, and reserve a separate, later test window for final reporting.

## Offline vs. prospective ratings

Offline fitted skill trajectories are regularized estimates produced using the **entire training set**; that is allowed for training but cannot support leakage-free explanations of individual *training-game* updates. The validation replay computes every game's probability and player statistics expectation **before** using that game's observations to update ratings; only the training-fitted model coefficients are reused. The chronological split is by complete series; series crossing the split boundary are excluded rather than leaked. Use the validation file, not fitted-series history, to inspect pre/post Elo updates.

## Test without your data

```bash
python test_halo_context_elo.py
```

It generates a small synthetic CSV with aggressive players whose average lives tend to be shorter, runs an abbreviated train/validation fit, and verifies that probabilities, update bounds, player-game uniqueness, and outputs are sane. It does not establish actual performance on Halo games.
