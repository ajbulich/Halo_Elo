from __future__ import annotations

"""
Bayesian Halo rating model with:

1. Canonical account / alt-account merging.
2. A time-dependent persistent skill baseline.
3. Mean-reverting continuous-time player form.
4. Robust posterior-derived player performance volatility.
5. Player-specific response to stronger/weaker-than-usual opposition.
6. Seven-dimensional player style.
7. Mode/style fit.
8. Pairwise chemistry.
9. Opponent-adjusted telemetry.
10. Separate objective-involvement likelihood.
11. Derived pressure/exposure telemetry diagnostic.
12. Chronological development split with validation checkpointing.
13. Optional final production fit on 100% of the data.
14. Current, mode-specific, skill-history, form, difficulty-response,
    telemetry-profile, and predictive-performance outputs.

Persistent skill
----------------

For player i, let the first observed skill state be

    s_{i,1} = mu_i

and for later player-series appearances

    s_{i,n}
        =
    s_{i,n-1}
        +
    tau_drift * sqrt(dt / DRIFT_TIME_UNIT_DAYS) * eps_{i,n},

    eps_{i,n} ~ Normal(0, 1).

This is a continuous-time-scaled random walk. Genuine improvement or decline is
persistent rather than being pulled back toward an old long-run mean.

Mean-reverting form
-------------------

Each player also has a short-term form process. For player i,

    rho(dt) = exp(-dt / form_decay_days)

and, conditional on the previous series,

    f_{i,n}
        ~
    Normal(
        rho(dt) * f_{i,n-1},
        tau_form * sqrt(1 - rho(dt)^2)
    ).

The first form state is

    f_{i,1} ~ Normal(0, tau_form).

This is the discrete transition law of a stationary Ornstein-Uhlenbeck process.
The fitted OU process uses one population stationary form scale tau_form.
Player-specific volatility is deliberately NOT given its own free latent scale,
because that can absorb model misfit and become pathologically large.

Instead, after posterior inference, each player's volatility is estimated from
their historical posterior form trajectory and shrunk toward the population
tau_form. Established players are therefore driven mostly by their own observed
form variation, while sparse players remain close to the population value.

Opponent-difficulty response
----------------------------

Each player also has a persistent difficulty-response slope c_i. For a
particular player-game observation, define

    d = participation-weighted mean persistent skill of the opposition

and let dbar_i be that player's participation-weighted mean opposition
difficulty over the FITTING data only. The centred difficulty covariate is

    d_tilde = d - dbar_i.

The effective performance entering outcomes and general telemetry is

    p = s + f + c_i * d_tilde.

The c_i population is hierarchically regularised and constrained to have mean
zero across fitted players. Positive c_i means the player holds up better than
the population average when facing opposition stronger than the player's own
usual schedule; negative c_i means performance falls off more than average.
Because d_tilde is centred within player, c_i is much less confounded with
baseline skill than an uncentred lobby-strength coefficient.

In rating units, c_i has an especially convenient interpretation:

    DifficultyResponsePer100 = 100 * c_i

which is the expected change in the player's performance rating for a
+100-rating change in opponent strength relative to that player's usual
opposition.

The two temporal components have different meanings:

    skill:
        slow, persistent evolution

    form:
        short-term, mean-reverting hot/cold state

Prospective prediction
----------------------

Validation data never update latent skill or form. For a known validation
player, the model starts from the player's LAST fitted skill and form state.

Expected future skill remains the last fitted skill because the random-walk
innovation has mean zero.

Expected future form is

    E[f_future | f_last]
        =
    exp(-dt / form_decay_days) * f_last.

Thus recent hot/cold form can carry into the next session and gradually decay
toward zero with inactivity.

Pressure / exposure diagnostic
-----------------------------

DamageTakenPerLife remains a predicted telemetry dimension but is NOT forced
to increase monotonically with scalar skill. ObjectiveFraction remains a
separate likelihood because it is structurally unavailable in some modes.

A derived pressure index is computed only AFTER posterior prediction:

    PressureIndex
        =
    (PredictedDamagePerMinute / mode_mean_damage_per_minute)
    *
    (PredictedDamageTakenPerLife / mode_mean_damage_taken_per_life).

It is not added as an extra likelihood dimension, avoiding double-counting the
two telemetry variables from which it is exactly constructed.

Leaderboard volatility
----------------------

The output includes two different uncertainty concepts:

    CurrentRatingSigma
        posterior uncertainty about persistent skill.

    PerformanceVolatility
        posterior-derived SD of the player's historical short-term form,
        shrunk toward the population form SD and expressed in rating points.

It also reports

    ExpectedNextPerformanceRating
    NextPerformanceSigma

for a new series at the end of the fitted data window. The latter is a
posterior-predictive standard deviation and therefore includes parameter
uncertainty, skill drift since the player's last series, current-form
uncertainty, and new mean-reverting form innovation.

Once the architecture is accepted, set:

    FINAL_FIT = True

to fit the approved model to all available series for the production
leaderboard.
"""

import math
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl

import torch
import torch.nn.functional as F

import pyro
import pyro.distributions as dist

from pyro.infer import SVI, Trace_ELBO
from pyro.infer.autoguide import AutoLowRankMultivariateNormal
from pyro.infer.autoguide.initialization import init_to_feasible
from pyro.optim import ClippedAdam


# ================================================================
# CONFIG
# ================================================================

PARQUET_PATH = Path("bigger_player_games.parquet")
ALIASES_PATH = Path("account_aliases.csv")

SEED = 42

# Development:
#   False -> chronological train/validation split and best-val checkpoint.
#
# Production:
#   True  -> fit all series; no holdout evaluation.
FINAL_FIT = False

TRAIN_FRACTION = 0.80


# ================================================================
# TIME-DEPENDENT SKILL
# ================================================================

DRIFT_TIME_UNIT_DAYS = 7.0
DRIFT_PRIOR_SCALE = 0.04
MIN_DRIFT_GAP_DAYS = 1.0 / 24.0
MAX_DRIFT_GAP_DAYS = None


# ================================================================
# MEAN-REVERTING PLAYER FORM
# ================================================================
#
# tau_form is the population stationary short-term form SD.
#
# The population scale tau_form is learned. Player-specific volatility
# is estimated AFTER inference from each
# player's posterior form trajectory, with variance shrinkage toward
# the population tau_form. This avoids a free per-player noise-scale
# parameter absorbing model misspecification.
#
# FORM_VOLATILITY_PRIOR_SERIES is the equivalent number of series in
# the population-variance shrinkage prior. Larger values mean stronger
# shrinkage for sparse players; established players are barely affected.
#
# form_decay_days is an e-folding time:
#
#   rho(dt) = exp(-dt / form_decay_days)
#
# A half-life is therefore:
#
#   form_half_life_days = ln(2) * form_decay_days
# ================================================================

USE_PLAYER_SERIES_FORM = True

FORM_PRIOR_SCALE = 0.20

FORM_VOLATILITY_PRIOR_SERIES = 20.0

FORM_DECAY_MEDIAN_DAYS = 2.0
FORM_DECAY_LOG_SD = 1.0

# Numerical floor for sqrt(1-rho^2).
FORM_TRANSITION_MIN_VARIANCE = 1e-8

# Leaderboard forecast time. 0 means:
#
#   "If the player starts a new series at the end of the fitted
#    data window."
#
# Increase this if you want, for example, a one-day-ahead forecast.
PERFORMANCE_FORECAST_EXTRA_DAYS = 0.0

USE_SERIES_EFFECT = False
SERIES_EFFECT_PRIOR_SCALE = 0.25


# ================================================================
# OPPONENT-DIFFICULTY RESPONSE
# ================================================================
#
# c_i is the player's response to opposition strength relative to
# that player's OWN usual opposition.
#
# In rating units:
#
#     +100 opponent rating -> +100 * c_i performance rating
#
# Therefore a prior scale of 0.10 corresponds to roughly 10 rating
# points of response per +100 opponent rating for one population SD.
#
# Set this False for a direct ablation against the same architecture.
# ================================================================

USE_DIFFICULTY_RESPONSE = True
DIFFICULTY_RESPONSE_PRIOR_SCALE = 0.10

DIFFICULTY_CURVE_OPPONENT_RATINGS = (
    1400.0,
    1500.0,
    1600.0,
    1700.0,
)

DIFFICULTY_DISPLAY_MIN_SERIES = 10


# ================================================================
# STYLE DIMENSIONS
# ================================================================

GENERAL_TELEMETRY_COLS = [
    "KillsPerMinute",
    "AssistsPerMinute",
    "DamageDealtPerMinute",
    "AvgDamagePerLife",
    "AvgDamageTakenPerLife",
    "AvgLifeSeconds",
]

STYLE_NAMES = [
    "KPM",
    "APM",
    "DamagePM",
    "DamageDealtPerLife",
    "DamageTakenPerLife",
    "AvgLife",
    "ObjectiveFraction",
]

OBJECTIVE_COL = "ObjectiveFraction"

GENERAL_TELEMETRY_DIM = len(GENERAL_TELEMETRY_COLS)
STYLE_DIM = len(STYLE_NAMES)
OBJECTIVE_STYLE_INDEX = 6

DAMAGE_PER_MINUTE_INDEX = GENERAL_TELEMETRY_COLS.index(
    "DamageDealtPerMinute"
)

DAMAGE_TAKEN_PER_LIFE_INDEX = GENERAL_TELEMETRY_COLS.index(
    "AvgDamageTakenPerLife"
)

PRESSURE_INDEX_EPS = 1e-6


# ================================================================
# WHICH GENERAL TELEMETRY FEATURES GET A POSITIVE SKILL EFFECT?
# ================================================================

ABILITY_GENERAL_INDICES = [0, 1, 2, 3, 5]
ABILITY_NAMES = [
    GENERAL_TELEMETRY_COLS[i]
    for i in ABILITY_GENERAL_INDICES
]
NUM_ABILITY_INDICATORS = len(ABILITY_GENERAL_INDICES)


# ================================================================
# INFERENCE
# ================================================================

VI_RANK = 40
VI_STEPS = 5000
VI_LR = 5e-3

PRINT_EVERY = 100
VAL_EVERY = 250

POSTERIOR_SAMPLES = 1500

TELEMETRY_DF = 4.0
OBJECTIVE_DF = 4.0
MIN_TELEMETRY_PARTICIPATION = 0.10


# ================================================================
# LEADERBOARDS
# ================================================================

CONSERVATIVE_K = 2.0
MIN_SERIES_FOR_DISPLAY = 1
TOP_N = 40
SLAYER_MODE_NAME = "Slayer"


# ================================================================
# REPRODUCIBILITY / DEVICE
# ================================================================

torch.manual_seed(SEED)
np.random.seed(SEED)
pyro.set_rng_seed(SEED)

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(f"Device: {device}")
print(f"FINAL_FIT: {FINAL_FIT}")
print(
    f"USE_DIFFICULTY_RESPONSE: "
    f"{USE_DIFFICULTY_RESPONSE}"
)


# ================================================================
# CONSOLE TABLE HELPER
# ================================================================
#
# Polars will otherwise aggressively wrap long string columns when a
# table is wide. A very large table-width budget keeps gamertags on a
# single rendered line in leaderboard output.
# ================================================================

def print_polars_no_wrap(
    frame: pl.DataFrame,
    rows: int = -1,
) -> None:

    with pl.Config(
        tbl_rows=rows,
        tbl_cols=-1,
        fmt_str_lengths=200,
        tbl_width_chars=1000,
    ):
        print(frame)


# ================================================================
# HELPERS: TIME
# ================================================================

def add_started_at_seconds(
    frame: pl.DataFrame,
    source_col: str = "EffectiveStartedAt",
    output_col: str = "_StartedAtSeconds",
) -> pl.DataFrame:
    """Convert seconds/ms/us/ns epoch or Datetime to Unix seconds."""

    dtype = frame.schema[source_col]

    if isinstance(dtype, pl.Datetime):
        return frame.with_columns(
            pl.col(source_col)
            .dt.epoch(time_unit="s")
            .cast(pl.Float64)
            .alias(output_col)
        )

    numeric = (
        frame
        .select(
            pl.col(source_col)
            .cast(pl.Float64, strict=False)
            .alias("_t")
        )
        .get_column("_t")
        .drop_nulls()
    )

    if len(numeric) == 0:
        raise ValueError(
            f"Could not derive numeric timestamps from {source_col!r}."
        )

    median_abs = float(
        np.nanmedian(
            np.abs(
                numeric.to_numpy()
            )
        )
    )

    if median_abs < 1e11:
        divisor = 1.0
    elif median_abs < 1e14:
        divisor = 1e3
    elif median_abs < 1e17:
        divisor = 1e6
    else:
        divisor = 1e9

    return frame.with_columns(
        (
            pl.col(source_col)
            .cast(pl.Float64, strict=False)
            /
            divisor
        )
        .alias(output_col)
    )


# ================================================================
# 1. LOAD DATA
# ================================================================

df = pl.read_parquet(PARQUET_PATH)

df = df.with_columns(
    pl.col("XboxXuid").cast(pl.String)
)


# ================================================================
# 2. SERIES KEY
# ================================================================

if "_SeriesKey" not in df.columns:

    df = df.with_columns(
        pl.concat_str(
            [
                pl.col("GuildId").cast(pl.String),
                pl.lit("::"),
                pl.col("QueueNumber").cast(pl.String),
            ]
        )
        .alias("_SeriesKey")
    )


# ================================================================
# 3. PRESERVE ORIGINAL ACCOUNT IDENTITY
# ================================================================

df = df.with_columns(
    pl.col("XboxXuid")
    .alias("OriginalXboxXuid"),

    pl.col("GamertagSnapshot")
    .cast(pl.String)
    .alias("OriginalGamertagSnapshot"),
)


# ================================================================
# 4. CANONICALISE ALT ACCOUNTS
# ================================================================

if ALIASES_PATH.exists():

    aliases = pl.read_csv(
        ALIASES_PATH,
        schema_overrides={
            "XboxXuid": pl.String,
            "CanonicalXboxXuid": pl.String,
            "CanonicalGamertag": pl.String,
        },
    )

    aliases = aliases.rename(
        {
            "XboxXuid":
                "OriginalXboxXuid"
        }
    )

    duplicate_aliases = (
        aliases
        .group_by("OriginalXboxXuid")
        .len()
        .filter(
            pl.col("len") > 1
        )
    )

    if duplicate_aliases.height > 0:
        raise ValueError(
            "Duplicate source XboxXuid entries found in account_aliases.csv."
        )

    source_xuids = set(
        df["OriginalXboxXuid"]
        .unique()
        .to_list()
    )

    alias_xuids = set(
        aliases["OriginalXboxXuid"]
        .unique()
        .to_list()
    )

    unmatched_alias_xuids = sorted(
        alias_xuids
        -
        source_xuids
    )

    if unmatched_alias_xuids:
        print()
        print(
            "WARNING: these source XUIDs from account_aliases.csv "
            "do not occur in the dataset:"
        )
        for xuid in unmatched_alias_xuids:
            print(f"  {xuid}")

    df = df.join(
        aliases,
        on="OriginalXboxXuid",
        how="left",
    )

    df = df.with_columns(
        pl.coalesce(
            [
                pl.col("CanonicalXboxXuid"),
                pl.col("OriginalXboxXuid"),
            ]
        )
        .alias("XboxXuid"),

        pl.coalesce(
            [
                pl.col("CanonicalGamertag"),
                pl.col("OriginalGamertagSnapshot"),
            ]
        )
        .alias("GamertagSnapshot"),
    )

    print()
    print("Applied account alias mapping.")

    alias_audit = (
        df
        .filter(
            pl.col("CanonicalXboxXuid").is_not_null()
        )
        .select(
            [
                "OriginalXboxXuid",
                "OriginalGamertagSnapshot",
                "XboxXuid",
                "GamertagSnapshot",
            ]
        )
        .unique()
        .sort(
            [
                "GamertagSnapshot",
                "OriginalGamertagSnapshot",
            ]
        )
    )

    print()
    print("Alias mapping audit:")

    with pl.Config(
        tbl_rows=-1,
        tbl_cols=-1,
        fmt_str_lengths=100,
    ):
        print(alias_audit)

else:

    print()
    print(
        "No account_aliases.csv found; using original Xbox identities."
    )


# ================================================================
# EXCLUDE KNOWN BAD SERIES
# ================================================================
#
# These are excluded before any modelling checks. _SeriesKey already
# contains GuildId::QueueNumber, so the exclusion is guild-specific.
# ================================================================

EXCLUDED_SERIES_KEYS = {
    "1238795949266964560::5084",
}

bad_series_mask = (
    pl.col("_SeriesKey")
    .is_in(
        list(
            EXCLUDED_SERIES_KEYS
        )
    )
)

excluded_rows = (
    df
    .filter(
        bad_series_mask
    )
)

print()
print("EXCLUDING KNOWN BAD SERIES:")

if excluded_rows.height > 0:

    print(
        excluded_rows
        .group_by("_SeriesKey")
        .agg(
            pl.len()
            .alias("PlayerRows"),

            pl.col("EffectiveMatchId")
            .n_unique()
            .alias("Games"),

            pl.col("XboxXuid")
            .n_unique()
            .alias("Players"),
        )
    )

else:

    print(
        "None of the configured excluded series were found."
    )

df = (
    df
    .filter(
        ~bad_series_mask
    )
)

print(
    f"Rows remaining after exclusions: "
    f"{df.height:,}"
)


# ================================================================
# 5. FILTER TO NORMAL TEAMS
# ================================================================

df = df.filter(
    pl.col("TeamId").is_in([0, 1])
)


# ================================================================
# 6. CHECK CANONICAL MERGING DID NOT CREATE DUPLICATES
# ================================================================

canonical_duplicates = (
    df
    .group_by(
        [
            "_SeriesKey",
            "EffectiveMatchId",
            "XboxXuid",
        ]
    )
    .agg(
        pl.len()
        .alias("NumRows"),

        pl.col("OriginalXboxXuid")
        .unique()
        .alias("OriginalXboxXuids"),

        pl.col("OriginalGamertagSnapshot")
        .unique()
        .alias("OriginalGamertags"),

        pl.col("TeamId")
        .unique()
        .alias("TeamIds"),
    )
    .filter(
        pl.col("NumRows") > 1
    )
)

if canonical_duplicates.height > 0:

    print()
    print(
        "Canonicalisation produced multiple rows for the same "
        "physical player within an effective game:"
    )

    with pl.Config(
        tbl_rows=100,
        tbl_cols=-1,
        fmt_str_lengths=100,
    ):
        print(canonical_duplicates)

    raise ValueError(
        "Resolve duplicate canonical player/game rows before training."
    )


# ================================================================
# 7. REQUIRED COLUMNS
# ================================================================

required_columns = [
    "XboxXuid",
    "GamertagSnapshot",
    "_SeriesKey",
    "EffectiveMatchId",
    "EffectiveStartedAt",
    "TeamId",
    "GameWon",
    "ModeName",
    "ParticipationFraction",
    "ParticipationSeconds",
    "PlayerFirstFragmentIndex",
    "PlayerLastFragmentIndex",
    "Kills",
    "Assists",
    "Deaths",
    "DamageDealt",
    "DamageTaken",
    "KillsPerMinute",
    "DamageDealtPerMinute",
    "AvgDamagePerLife",
    "AvgLifeSeconds",
    "ObjectiveTimeSeconds",
]

missing_columns = [
    col
    for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        "Missing required columns:\n"
        +
        "\n".join(missing_columns)
    )


# ================================================================
# 8. DERIVED TELEMETRY
# ================================================================

if "AssistsPerMinute" not in df.columns:

    df = df.with_columns(
        pl.when(
            pl.col("ParticipationSeconds") > 0
        )
        .then(
            pl.col("Assists")
            /
            (
                pl.col("ParticipationSeconds")
                /
                60.0
            )
        )
        .otherwise(None)
        .alias("AssistsPerMinute")
    )


if "PlayerFragmentCount" in df.columns:

    estimated_lives = (
        pl.col("Deaths").cast(pl.Float64)
        +
        pl.col("PlayerFragmentCount").cast(pl.Float64)
    )

else:

    estimated_lives = (
        pl.when(
            (pl.col("AvgDamagePerLife") > 0)
            &
            (pl.col("DamageDealt") > 0)
        )
        .then(
            pl.col("DamageDealt")
            /
            pl.col("AvgDamagePerLife")
        )
        .otherwise(
            pl.col("Deaths").cast(pl.Float64)
            +
            1.0
        )
    )

estimated_lives = pl.max_horizontal(
    estimated_lives,
    pl.lit(1.0),
)

df = df.with_columns(
    (
        pl.col("DamageTaken")
        /
        estimated_lives
    )
    .alias("AvgDamageTakenPerLife")
)


df = df.with_columns(
    pl.when(
        pl.col("ObjectiveTimeSeconds").is_not_null()
        &
        (pl.col("ParticipationSeconds") > 0)
    )
    .then(
        (
            pl.col("ObjectiveTimeSeconds")
            /
            pl.col("ParticipationSeconds")
        )
        .clip(0.0, 1.0)
    )
    .otherwise(None)
    .alias(OBJECTIVE_COL)
)


# ================================================================
# 9. NORMALISE TIMESTAMPS TO SECONDS
# ================================================================

df = add_started_at_seconds(
    df,
    source_col="EffectiveStartedAt",
    output_col="_StartedAtSeconds",
)


# ================================================================
# 10. DATA SUMMARY
# ================================================================

print()
print(f"Rows:         {df.height:,}")
print(
    "Games:        "
    f"{df.select(['_SeriesKey', 'EffectiveMatchId']).unique().height:,}"
)
print(f"Series:       {df['_SeriesKey'].n_unique():,}")
print(f"Unique XUIDs: {df['XboxXuid'].n_unique():,}")


# ================================================================
# 11. CHRONOLOGICAL SERIES ORDER
# ================================================================

series_order = (
    df
    .group_by("_SeriesKey")
    .agg(
        pl.col("_StartedAtSeconds")
        .min()
        .alias("SeriesStartedAtSeconds")
    )
    .sort("SeriesStartedAtSeconds")
)


if FINAL_FIT:

    fit_series_keys = (
        series_order["_SeriesKey"]
        .to_list()
    )

    val_series_keys = []

else:

    n_fit_series = int(
        series_order.height
        *
        TRAIN_FRACTION
    )

    n_fit_series = max(
        1,
        min(
            n_fit_series,
            series_order.height - 1,
        ),
    )

    fit_series_keys = (
        series_order
        .head(n_fit_series)
        ["_SeriesKey"]
        .to_list()
    )

    val_series_keys = (
        series_order
        .slice(n_fit_series)
        ["_SeriesKey"]
        .to_list()
    )


fit_df = df.filter(
    pl.col("_SeriesKey").is_in(
        fit_series_keys
    )
)

val_df = (
    None
    if FINAL_FIT
    else
    df.filter(
        pl.col("_SeriesKey").is_in(
            val_series_keys
        )
    )
)


print()
print(f"Fit series: {len(fit_series_keys):,}")

if not FINAL_FIT:
    print(f"Val series: {len(val_series_keys):,}")


# ================================================================
# 12. FIT PLAYER VOCAB
# ================================================================

fit_players = sorted(
    fit_df["XboxXuid"]
    .unique()
    .to_list()
)

player_to_idx = {
    xuid:
        idx + 1
    for idx, xuid
    in enumerate(fit_players)
}

NUM_PLAYERS = len(player_to_idx)


# ================================================================
# 13. MODE VOCAB
# ================================================================

fit_modes = sorted(
    fit_df["ModeName"]
    .unique()
    .to_list()
)

mode_to_idx = {
    mode:
        idx + 1
    for idx, mode
    in enumerate(fit_modes)
}

NUM_MODES = len(mode_to_idx)


# ================================================================
# 14. SERIES VOCAB
# ================================================================

fit_series_to_idx = {
    series:
        idx
    for idx, series
    in enumerate(fit_series_keys)
}

val_series_to_idx = {
    series:
        idx
    for idx, series
    in enumerate(val_series_keys)
}


print()
print(f"Fit players: {NUM_PLAYERS:,}")
print(f"Fit modes:   {NUM_MODES:,}")


# ================================================================
# 15. BUILD TIME-ORDERED PLAYER-SERIES SKILL STATES
# ================================================================

def build_dynamic_state_system(
    frame: pl.DataFrame,
    player_to_idx: dict,
) -> dict:

    appearances = (
        frame
        .group_by(
            [
                "XboxXuid",
                "_SeriesKey",
            ]
        )
        .agg(
            pl.col("_StartedAtSeconds")
            .min()
            .alias("SeriesStartedAtSeconds")
        )
        .with_columns(
            pl.col("XboxXuid")
            .replace_strict(
                player_to_idx,
                default=None,
            )
            .cast(pl.Int64)
            .alias("PlayerIdx")
        )
        .sort(
            [
                "PlayerIdx",
                "SeriesStartedAtSeconds",
                "_SeriesKey",
            ]
        )
    )

    state_map = {}
    state_records = []

    player_state_lengths = []
    transition_delta_units = []

    first_state_by_xuid = {}
    last_state_by_xuid = {}

    next_state_idx = 1

    for player_idx in range(
        1,
        len(player_to_idx) + 1,
    ):

        player_rows = (
            appearances
            .filter(
                pl.col("PlayerIdx")
                ==
                player_idx
            )
            .sort(
                [
                    "SeriesStartedAtSeconds",
                    "_SeriesKey",
                ]
            )
        )

        rows = player_rows.to_dicts()

        if not rows:
            raise RuntimeError(
                f"Player index {player_idx} has no state rows."
            )

        player_state_lengths.append(
            len(rows)
        )

        previous_state_idx = 0
        previous_time = None

        for local_index, row in enumerate(rows):

            xuid = row["XboxXuid"]
            series_key = row["_SeriesKey"]
            t_seconds = float(
                row["SeriesStartedAtSeconds"]
            )

            state_idx = next_state_idx
            next_state_idx += 1

            state_map[
                (
                    xuid,
                    series_key,
                )
            ] = state_idx

            if local_index == 0:

                delta_days = 0.0
                first_state_by_xuid[xuid] = state_idx

            else:

                # Keep the true inter-series gap for the OU form
                # process. The skill random walk can still use its
                # own minimum/maximum gap treatment.
                delta_days = max(
                    0.0,
                    (
                        t_seconds
                        -
                        previous_time
                    )
                    /
                    86400.0,
                )

                skill_delta_days = max(
                    delta_days,
                    MIN_DRIFT_GAP_DAYS,
                )

                if MAX_DRIFT_GAP_DAYS is not None:
                    skill_delta_days = min(
                        skill_delta_days,
                        float(
                            MAX_DRIFT_GAP_DAYS
                        ),
                    )

                transition_delta_units.append(
                    skill_delta_days
                    /
                    DRIFT_TIME_UNIT_DAYS
                )

            state_records.append(
                {
                    "StateIdx":
                        state_idx,

                    "XboxXuid":
                        xuid,

                    "PlayerIdx":
                        player_idx,

                    "SeriesKey":
                        series_key,

                    "SeriesStartedAtUnix":
                        int(round(t_seconds)),

                    "PreviousStateIdx":
                        previous_state_idx,

                    "DeltaDays":
                        float(delta_days),
                }
            )

            previous_state_idx = state_idx
            previous_time = t_seconds

        last_state_by_xuid[
            rows[-1]["XboxXuid"]
        ] = previous_state_idx

    state_records_df = pl.DataFrame(
        state_records
    )

    state_player_core_idx = torch.tensor(
        (
            state_records_df[
                "PlayerIdx"
            ].to_numpy()
            -
            1
        ),
        dtype=torch.long,
        device=device,
    )

    transition_rows_df = (
        state_records_df
        .filter(
            pl.col("PreviousStateIdx") > 0
        )
    )

    transition_current_rows = torch.tensor(
        (
            transition_rows_df[
                "StateIdx"
            ].to_numpy()
            -
            1
        ),
        dtype=torch.long,
        device=device,
    )

    transition_previous_rows = torch.tensor(
        (
            transition_rows_df[
                "PreviousStateIdx"
            ].to_numpy()
            -
            1
        ),
        dtype=torch.long,
        device=device,
    )

    transition_delta_days = torch.tensor(
        transition_rows_df[
            "DeltaDays"
        ].to_numpy(),
        dtype=torch.float32,
        device=device,
    )

    first_state_time_by_xuid = {}

    last_state_time_by_xuid = {}

    for row in state_records:

        xuid = row[
            "XboxXuid"
        ]

        t_seconds = float(
            row[
                "SeriesStartedAtUnix"
            ]
        )

        if xuid not in first_state_time_by_xuid:
            first_state_time_by_xuid[
                xuid
            ] = t_seconds

        last_state_time_by_xuid[
            xuid
        ] = t_seconds

    return {
        "state_map":
            state_map,

        "state_records":
            state_records_df,

        "player_state_lengths":
            player_state_lengths,

        "state_player_core_idx":
            state_player_core_idx,

        "transition_current_rows":
            transition_current_rows,

        "transition_previous_rows":
            transition_previous_rows,

        "transition_delta_days":
            transition_delta_days,

        "transition_delta_units":
            torch.tensor(
                transition_delta_units,
                dtype=torch.float32,
                device=device,
            ),

        "num_states":
            len(state_records),

        "num_transitions":
            len(transition_delta_units),

        "first_state_by_xuid":
            first_state_by_xuid,

        "last_state_by_xuid":
            last_state_by_xuid,

        "first_state_time_by_xuid":
            first_state_time_by_xuid,

        "last_state_time_by_xuid":
            last_state_time_by_xuid,
    }


state_system = build_dynamic_state_system(
    fit_df,
    player_to_idx,
)

NUM_SKILL_STATES = state_system[
    "num_states"
]

NUM_SKILL_TRANSITIONS = state_system[
    "num_transitions"
]


print()
print(
    f"Dynamic skill states:      "
    f"{NUM_SKILL_STATES:,}"
)
print(
    f"Dynamic skill transitions: "
    f"{NUM_SKILL_TRANSITIONS:,}"
)


# ================================================================
# 16. FIT-ONLY TELEMETRY NORMALISATION
# ================================================================

fit_telemetry_np = (
    fit_df
    .select(
        [
            pl.col(col)
            .cast(pl.Float64)
            .fill_null(float("nan"))
            for col in GENERAL_TELEMETRY_COLS
        ]
    )
    .to_numpy()
    .astype(np.float32)
)

telemetry_mean = np.nanmean(
    fit_telemetry_np,
    axis=0,
)

telemetry_std = np.nanstd(
    fit_telemetry_np,
    axis=0,
)

telemetry_std = np.where(
    telemetry_std < 1e-6,
    1.0,
    telemetry_std,
)

print()
print("General telemetry normalisation:")

for name, mean, std in zip(
    GENERAL_TELEMETRY_COLS,
    telemetry_mean,
    telemetry_std,
):
    print(
        f"{name:28s} "
        f"mean={mean:9.4f} "
        f"std={std:9.4f}"
    )


objective_fit_np = (
    fit_df
    .filter(
        pl.col(OBJECTIVE_COL)
        .is_not_null()
    )
    .get_column(OBJECTIVE_COL)
    .to_numpy()
    .astype(np.float32)
)

if objective_fit_np.size == 0:
    raise ValueError(
        "No objective observations found in fit data."
    )

objective_mean = float(
    np.mean(objective_fit_np)
)

objective_std = float(
    np.std(objective_fit_np)
)

if objective_std < 1e-6:
    objective_std = 1.0

print()
print(
    f"{OBJECTIVE_COL:28s} "
    f"mean={objective_mean:9.4f} "
    f"std={objective_std:9.4f}"
)


# ================================================================
# EMPIRICAL MODE BASELINES FOR DERIVED PRESSURE INDEX
# ================================================================
#
# These are not extra model targets. They are only denominators used
# to make the posterior-derived pressure index dimensionless.
# ================================================================

mode_pressure_baseline = (
    fit_df
    .group_by("ModeName")
    .agg(
        pl.col("DamageDealtPerMinute")
        .mean()
        .alias("ModeMeanDamagePerMinute"),

        pl.col("AvgDamageTakenPerLife")
        .mean()
        .alias("ModeMeanDamageTakenPerLife"),
    )
)

mode_pressure_lookup = {
    mode_name: (
        float(mean_damage_per_minute),
        float(mean_damage_taken_per_life),
    )
    for (
        mode_name,
        mean_damage_per_minute,
        mean_damage_taken_per_life,
    )
    in mode_pressure_baseline.iter_rows()
}


# ================================================================
# 17. ABILITY BASIS
# ================================================================

ABILITY_BASIS = torch.zeros(
    NUM_ABILITY_INDICATORS,
    GENERAL_TELEMETRY_DIM,
    dtype=torch.float32,
    device=device,
)

for beta_index, telemetry_index in enumerate(
    ABILITY_GENERAL_INDICES
):
    ABILITY_BASIS[
        beta_index,
        telemetry_index,
    ] = 1.0


# ================================================================
# 18. SYMMETRIC CHEMISTRY BASIS
# ================================================================

def make_symmetric_basis(
    k: int,
    device: torch.device,
) -> torch.Tensor:

    basis = []

    for i in range(k):
        for j in range(i, k):

            matrix = torch.zeros(
                k,
                k,
                dtype=torch.float32,
                device=device,
            )

            matrix[i, j] = 1.0

            if i != j:
                matrix[j, i] = 1.0

            basis.append(matrix)

    return torch.stack(basis)


CHEMISTRY_BASIS = make_symmetric_basis(
    STYLE_DIM,
    device,
)

NUM_CHEMISTRY_PARAMETERS = int(
    CHEMISTRY_BASIS.shape[0]
)


# ================================================================
# 19. SPARSE DATA BUILDER
# ================================================================

def build_sparse_bayesian_data(
    frame: pl.DataFrame,
    player_to_idx: dict,
    mode_to_idx: dict,
    series_to_idx: dict,
    telemetry_mean: np.ndarray,
    telemetry_std: np.ndarray,
    objective_mean: float,
    objective_std: float,
    state_map: dict | None = None,
    fallback_state_by_xuid: dict | None = None,
    fallback_state_time_by_xuid: dict | None = None,
    use_form: bool = False,
) -> dict:

    def resolve_skill_state(
        xuid: str,
        series_key: str,
    ) -> int:

        if state_map is not None:
            return int(
                state_map.get(
                    (
                        xuid,
                        series_key,
                    ),
                    0,
                )
            )

        if fallback_state_by_xuid is not None:
            return int(
                fallback_state_by_xuid.get(
                    xuid,
                    0,
                )
            )

        return 0

    series_start_lookup = {
        series_key:
            float(
                started_at
            )
        for series_key, started_at
        in (
            frame
            .group_by(
                "_SeriesKey"
            )
            .agg(
                pl.col(
                    "_StartedAtSeconds"
                )
                .min()
                .alias(
                    "SeriesStartedAtSeconds"
                )
            )
            .iter_rows()
        )
    }

    def resolve_form_source(
        xuid: str,
        series_key: str,
        series_start_seconds: float,
    ) -> tuple[int, float]:

        # During fitting, the actual player-series form state exists.
        if use_form and state_map is not None:

            state_idx = int(
                state_map.get(
                    (
                        xuid,
                        series_key,
                    ),
                    0,
                )
            )

            return (
                state_idx,
                0.0,
            )

        # During prospective validation, start from the player's
        # final fitted form state and decay it forward in time.
        if (
            fallback_state_by_xuid is not None
            and
            fallback_state_time_by_xuid is not None
        ):

            state_idx = int(
                fallback_state_by_xuid.get(
                    xuid,
                    0,
                )
            )

            if state_idx == 0:

                return (
                    0,
                    0.0,
                )

            source_time = (
                fallback_state_time_by_xuid.get(
                    xuid,
                    None,
                )
            )

            if source_time is None:

                return (
                    0,
                    0.0,
                )

            delta_days = max(
                0.0,
                (
                    series_start_seconds
                    -
                    float(
                        source_time
                    )
                )
                /
                86400.0,
            )

            return (
                state_idx,
                delta_days,
            )

        return (
            0,
            0.0,
        )

    games = frame.partition_by(
        [
            "_SeriesKey",
            "EffectiveMatchId",
        ],
        maintain_order=True,
    )

    game_mode_idx = []
    game_series_idx = []
    game_win = []
    game_has_unknown_player = []

    participant_game_idx = []
    participant_player_idx = []
    participant_skill_state_idx = []
    participant_form_state_idx = []
    participant_form_delta_days = []
    participant_signed_weight = []

    participant_opp_obs_idx = []
    participant_opp_skill_state_idx = []
    participant_opp_weight = []

    pair_game_idx = []
    pair_player_i = []
    pair_player_j = []
    pair_sign = []
    pair_weight = []

    tele_player_idx = []
    tele_skill_state_idx = []
    tele_form_state_idx = []
    tele_form_delta_days = []
    tele_mode_idx = []
    tele_participation = []
    tele_obs = []

    tele_opp_obs_idx = []
    tele_opp_skill_state_idx = []
    tele_opp_weight = []

    objective_player_idx = []
    objective_mode_idx = []
    objective_participation = []
    objective_obs = []

    for game in games:

        rows = game.to_dicts()

        teams = {
            int(row["TeamId"])
            for row in rows
        }

        if teams != {0, 1}:
            continue

        game_index = len(game_win)

        series_key = rows[0][
            "_SeriesKey"
        ]

        series_start_seconds = (
            series_start_lookup[
                series_key
            ]
        )

        mode_name = rows[0][
            "ModeName"
        ]

        mode_idx = mode_to_idx.get(
            mode_name,
            0,
        )

        game_mode_idx.append(
            mode_idx
        )

        game_series_idx.append(
            series_to_idx[
                series_key
            ]
        )

        team1_rows = [
            row
            for row in rows
            if int(
                row["TeamId"]
            ) == 1
        ]

        team1_won = max(
            float(
                row["GameWon"]
            )
            for row in team1_rows
        )

        game_win.append(
            team1_won
        )

        has_unknown = False

        for row in rows:

            xuid = row[
                "XboxXuid"
            ]

            player_idx = player_to_idx.get(
                xuid,
                0,
            )

            if player_idx == 0:
                has_unknown = True

            skill_state_idx = resolve_skill_state(
                xuid,
                series_key,
            )

            (
                form_state_idx,
                form_delta_days,
            ) = resolve_form_source(
                xuid,
                series_key,
                series_start_seconds,
            )

            participation = row[
                "ParticipationFraction"
            ]

            if participation is None:
                participation = 1.0

            participation = float(
                participation
            )

            sign = (
                +1.0
                if int(
                    row["TeamId"]
                ) == 1
                else -1.0
            )

            participant_index = len(
                participant_game_idx
            )

            participant_game_idx.append(
                game_index
            )

            participant_player_idx.append(
                player_idx
            )

            participant_skill_state_idx.append(
                skill_state_idx
            )

            participant_form_state_idx.append(
                form_state_idx
            )

            participant_form_delta_days.append(
                form_delta_days
            )

            participant_signed_weight.append(
                sign
                *
                participation
            )

            # Opponent persistent-skill exposure used by the
            # player-specific difficulty-response term.
            team_id = int(
                row["TeamId"]
            )

            opponent_rows = [
                opponent
                for opponent in rows
                if int(
                    opponent["TeamId"]
                )
                !=
                team_id
            ]

            opponent_parts = []

            for opponent in opponent_rows:

                opp_part = opponent[
                    "ParticipationFraction"
                ]

                if opp_part is None:
                    opp_part = 1.0

                opponent_parts.append(
                    float(opp_part)
                )

            total_opp_part = sum(
                opponent_parts
            )

            if total_opp_part > 0:

                for opponent, opp_part in zip(
                    opponent_rows,
                    opponent_parts,
                ):

                    opp_state_idx = resolve_skill_state(
                        opponent[
                            "XboxXuid"
                        ],
                        series_key,
                    )

                    participant_opp_obs_idx.append(
                        participant_index
                    )

                    participant_opp_skill_state_idx.append(
                        opp_state_idx
                    )

                    participant_opp_weight.append(
                        opp_part
                        /
                        total_opp_part
                    )

        game_has_unknown_player.append(
            has_unknown
        )

        # --------------------------------------------------------
        # Chemistry pair exposure
        # --------------------------------------------------------
        # This uses the retained fragment interval proxy. Exact
        # retained-fragment overlap would be preferable if available.

        for team_id in [0, 1]:

            team_rows = [
                row
                for row in rows
                if int(
                    row["TeamId"]
                ) == team_id
            ]

            for row_a, row_b in combinations(
                team_rows,
                2,
            ):

                first_a = int(
                    row_a[
                        "PlayerFirstFragmentIndex"
                    ]
                )

                last_a = int(
                    row_a[
                        "PlayerLastFragmentIndex"
                    ]
                )

                first_b = int(
                    row_b[
                        "PlayerFirstFragmentIndex"
                    ]
                )

                last_b = int(
                    row_b[
                        "PlayerLastFragmentIndex"
                    ]
                )

                overlaps = (
                    max(
                        first_a,
                        first_b,
                    )
                    <=
                    min(
                        last_a,
                        last_b,
                    )
                )

                if not overlaps:
                    continue

                idx_a = player_to_idx.get(
                    row_a["XboxXuid"],
                    0,
                )

                idx_b = player_to_idx.get(
                    row_b["XboxXuid"],
                    0,
                )

                part_a = row_a[
                    "ParticipationFraction"
                ]

                part_b = row_b[
                    "ParticipationFraction"
                ]

                if part_a is None:
                    part_a = 1.0

                if part_b is None:
                    part_b = 1.0

                pair_game_idx.append(
                    game_index
                )

                pair_player_i.append(
                    idx_a
                )

                pair_player_j.append(
                    idx_b
                )

                pair_sign.append(
                    +1.0
                    if team_id == 1
                    else -1.0
                )

                pair_weight.append(
                    min(
                        float(part_a),
                        float(part_b),
                    )
                )

        for row in rows:

            xuid = row[
                "XboxXuid"
            ]

            player_idx = player_to_idx.get(
                xuid,
                0,
            )

            skill_state_idx = resolve_skill_state(
                xuid,
                series_key,
            )

            (
                form_state_idx,
                form_delta_days,
            ) = resolve_form_source(
                xuid,
                series_key,
                series_start_seconds,
            )

            team_id = int(
                row["TeamId"]
            )

            participation = row[
                "ParticipationFraction"
            ]

            if participation is None:
                participation = 1.0

            participation = float(
                participation
            )

            values = np.asarray(
                [
                    (
                        np.nan
                        if row[col] is None
                        else float(
                            row[col]
                        )
                    )
                    for col
                    in GENERAL_TELEMETRY_COLS
                ],
                dtype=np.float32,
            )

            if np.all(
                np.isfinite(values)
            ):

                opponent_rows = [
                    opponent
                    for opponent in rows
                    if int(
                        opponent["TeamId"]
                    )
                    !=
                    team_id
                ]

                opponent_parts = []

                for opponent in opponent_rows:

                    opp_part = opponent[
                        "ParticipationFraction"
                    ]

                    if opp_part is None:
                        opp_part = 1.0

                    opponent_parts.append(
                        float(
                            opp_part
                        )
                    )

                total_opp_part = sum(
                    opponent_parts
                )

                if total_opp_part > 0:

                    tele_index = len(
                        tele_obs
                    )

                    standardized = (
                        values
                        -
                        telemetry_mean
                    ) / telemetry_std

                    tele_player_idx.append(
                        player_idx
                    )

                    tele_skill_state_idx.append(
                        skill_state_idx
                    )

                    tele_form_state_idx.append(
                        form_state_idx
                    )

                    tele_form_delta_days.append(
                        form_delta_days
                    )

                    tele_mode_idx.append(
                        mode_idx
                    )

                    tele_participation.append(
                        participation
                    )

                    tele_obs.append(
                        standardized
                    )

                    for opponent, opp_part in zip(
                        opponent_rows,
                        opponent_parts,
                    ):

                        opp_state_idx = resolve_skill_state(
                            opponent[
                                "XboxXuid"
                            ],
                            series_key,
                        )

                        tele_opp_obs_idx.append(
                            tele_index
                        )

                        tele_opp_skill_state_idx.append(
                            opp_state_idx
                        )

                        tele_opp_weight.append(
                            opp_part
                            /
                            total_opp_part
                        )

            objective_value = row.get(
                OBJECTIVE_COL,
                None,
            )

            if (
                objective_value is not None
                and
                np.isfinite(
                    float(
                        objective_value
                    )
                )
            ):

                standardized_objective = (
                    float(
                        objective_value
                    )
                    -
                    objective_mean
                ) / objective_std

                objective_player_idx.append(
                    player_idx
                )

                objective_mode_idx.append(
                    mode_idx
                )

                objective_participation.append(
                    participation
                )

                objective_obs.append(
                    standardized_objective
                )

    if not game_win:
        raise ValueError(
            "No valid games found."
        )

    if not tele_obs:
        raise ValueError(
            "No general telemetry rows found."
        )

    if not objective_obs:
        raise ValueError(
            "No objective observations found."
        )

    objective_active_mode_mask = np.zeros(
        len(mode_to_idx),
        dtype=bool,
    )

    for stored_mode_idx in set(
        objective_mode_idx
    ):
        if stored_mode_idx > 0:
            objective_active_mode_mask[
                stored_mode_idx - 1
            ] = True

    return {
        "num_players":
            len(player_to_idx),

        "num_modes":
            len(mode_to_idx),

        "num_series":
            len(series_to_idx),

        "num_games":
            len(game_win),

        "game_mode_idx":
            torch.tensor(
                game_mode_idx,
                dtype=torch.long,
                device=device,
            ),

        "game_series_idx":
            torch.tensor(
                game_series_idx,
                dtype=torch.long,
                device=device,
            ),

        "win":
            torch.tensor(
                game_win,
                dtype=torch.float32,
                device=device,
            ),

        "game_has_unknown_player":
            torch.tensor(
                game_has_unknown_player,
                dtype=torch.bool,
                device=device,
            ),

        "participant_game_idx":
            torch.tensor(
                participant_game_idx,
                dtype=torch.long,
                device=device,
            ),

        "participant_player_idx":
            torch.tensor(
                participant_player_idx,
                dtype=torch.long,
                device=device,
            ),

        "participant_skill_state_idx":
            torch.tensor(
                participant_skill_state_idx,
                dtype=torch.long,
                device=device,
            ),

        "participant_form_state_idx":
            torch.tensor(
                participant_form_state_idx,
                dtype=torch.long,
                device=device,
            ),

        "participant_form_delta_days":
            torch.tensor(
                participant_form_delta_days,
                dtype=torch.float32,
                device=device,
            ),

        "participant_signed_weight":
            torch.tensor(
                participant_signed_weight,
                dtype=torch.float32,
                device=device,
            ),

        "participant_opp_obs_idx":
            torch.tensor(
                participant_opp_obs_idx,
                dtype=torch.long,
                device=device,
            ),

        "participant_opp_skill_state_idx":
            torch.tensor(
                participant_opp_skill_state_idx,
                dtype=torch.long,
                device=device,
            ),

        "participant_opp_weight":
            torch.tensor(
                participant_opp_weight,
                dtype=torch.float32,
                device=device,
            ),

        "pair_game_idx":
            torch.tensor(
                pair_game_idx,
                dtype=torch.long,
                device=device,
            ),

        "pair_player_i":
            torch.tensor(
                pair_player_i,
                dtype=torch.long,
                device=device,
            ),

        "pair_player_j":
            torch.tensor(
                pair_player_j,
                dtype=torch.long,
                device=device,
            ),

        "pair_sign":
            torch.tensor(
                pair_sign,
                dtype=torch.float32,
                device=device,
            ),

        "pair_weight":
            torch.tensor(
                pair_weight,
                dtype=torch.float32,
                device=device,
            ),

        "tele_player_idx":
            torch.tensor(
                tele_player_idx,
                dtype=torch.long,
                device=device,
            ),

        "tele_skill_state_idx":
            torch.tensor(
                tele_skill_state_idx,
                dtype=torch.long,
                device=device,
            ),

        "tele_form_state_idx":
            torch.tensor(
                tele_form_state_idx,
                dtype=torch.long,
                device=device,
            ),

        "tele_form_delta_days":
            torch.tensor(
                tele_form_delta_days,
                dtype=torch.float32,
                device=device,
            ),

        "tele_mode_idx":
            torch.tensor(
                tele_mode_idx,
                dtype=torch.long,
                device=device,
            ),

        "tele_participation":
            torch.tensor(
                tele_participation,
                dtype=torch.float32,
                device=device,
            ),

        "telemetry":
            torch.tensor(
                np.stack(tele_obs),
                dtype=torch.float32,
                device=device,
            ),

        "tele_opp_obs_idx":
            torch.tensor(
                tele_opp_obs_idx,
                dtype=torch.long,
                device=device,
            ),

        "tele_opp_skill_state_idx":
            torch.tensor(
                tele_opp_skill_state_idx,
                dtype=torch.long,
                device=device,
            ),

        "tele_opp_weight":
            torch.tensor(
                tele_opp_weight,
                dtype=torch.float32,
                device=device,
            ),

        "objective_player_idx":
            torch.tensor(
                objective_player_idx,
                dtype=torch.long,
                device=device,
            ),

        "objective_mode_idx":
            torch.tensor(
                objective_mode_idx,
                dtype=torch.long,
                device=device,
            ),

        "objective_participation":
            torch.tensor(
                objective_participation,
                dtype=torch.float32,
                device=device,
            ),

        "objective":
            torch.tensor(
                objective_obs,
                dtype=torch.float32,
                device=device,
            ),

        "objective_active_mode_mask":
            torch.tensor(
                objective_active_mode_mask,
                dtype=torch.bool,
                device=device,
            ),
    }


# ================================================================
# 20. BUILD FIT / VALIDATION DATA
# ================================================================

fit_data = build_sparse_bayesian_data(
    fit_df,
    player_to_idx,
    mode_to_idx,
    fit_series_to_idx,
    telemetry_mean,
    telemetry_std,
    objective_mean,
    objective_std,
    state_map=state_system["state_map"],
    fallback_state_by_xuid=None,
    use_form=USE_PLAYER_SERIES_FORM,
)

if not FINAL_FIT:

    val_data = build_sparse_bayesian_data(
        val_df,
        player_to_idx,
        mode_to_idx,
        val_series_to_idx,
        telemetry_mean,
        telemetry_std,
        objective_mean,
        objective_std,
        state_map=None,
        fallback_state_by_xuid=state_system[
            "last_state_by_xuid"
        ],
        fallback_state_time_by_xuid=state_system[
            "last_state_time_by_xuid"
        ],
        use_form=False,
    )

else:

    val_data = None


print()
print(
    f"Fit games:             "
    f"{fit_data['win'].shape[0]:,}"
)
print(
    f"Fit telemetry rows:    "
    f"{fit_data['telemetry'].shape[0]:,}"
)
print(
    f"Fit objective rows:    "
    f"{fit_data['objective'].shape[0]:,}"
)

if not FINAL_FIT:
    print(
        f"Validation games:      "
        f"{val_data['win'].shape[0]:,}"
    )
    print(
        f"Validation games with unknown players: "
        f"{int(val_data['game_has_unknown_player'].sum().item()):,}"
    )


# ================================================================
# 21. LATENT TRANSFORM HELPERS
# ================================================================

def double_center_style(
    raw_style: torch.Tensor,
) -> torch.Tensor:

    player_mean = raw_style.mean(
        dim=1,
        keepdim=True,
    )

    feature_mean = raw_style.mean(
        dim=0,
        keepdim=True,
    )

    grand_mean = raw_style.mean()

    return (
        raw_style
        -
        player_mean
        -
        feature_mean
        +
        grand_mean
    )


def pad_unknown_vector(
    x: torch.Tensor,
) -> torch.Tensor:

    return torch.cat(
        [
            torch.zeros(
                1,
                dtype=x.dtype,
                device=x.device,
            ),
            x,
        ],
        dim=0,
    )


def pad_unknown_matrix(
    x: torch.Tensor,
) -> torch.Tensor:

    return torch.cat(
        [
            torch.zeros(
                1,
                x.shape[1],
                dtype=x.dtype,
                device=x.device,
            ),
            x,
        ],
        dim=0,
    )


def centre_objective_modes(
    raw_mode_effect: torch.Tensor,
    active_mask: torch.Tensor,
) -> torch.Tensor:

    if bool(
        active_mask.any().item()
    ):
        mean_active = raw_mode_effect[
            active_mask
        ].mean()
    else:
        mean_active = raw_mode_effect.new_tensor(
            0.0
        )

    centred = (
        raw_mode_effect
        -
        mean_active
    )

    return torch.where(
        active_mask,
        centred,
        torch.zeros_like(
            centred
        ),
    )


# ================================================================
# 22. PLAYER-SPECIFIC VOLATILITY IS DERIVED AFTER INFERENCE
# ================================================================
#
# The generative OU process uses one population stationary scale
# tau_form. A robust player-specific PerformanceVolatility metric is
# computed later from posterior historical form trajectories with
# variance shrinkage toward tau_form.
#
# This intentionally avoids a free per-player latent variance parameter.
# ================================================================


# ================================================================
# 23. RECONSTRUCT DYNAMIC SKILL CHAIN
# ================================================================

def reconstruct_dynamic_skill(
    initial_skill_core: torch.Tensor,
    tau_skill_drift: torch.Tensor,
    drift_innovations: torch.Tensor,
) -> torch.Tensor:

    lengths = state_system[
        "player_state_lengths"
    ]

    delta_units = state_system[
        "transition_delta_units"
    ]

    state_chunks = []
    transition_offset = 0

    for player_core_idx, n_states in enumerate(
        lengths
    ):

        initial = initial_skill_core[
            player_core_idx
        ]

        if n_states == 1:

            states = initial.reshape(1)

        else:

            n_transitions = (
                n_states
                -
                1
            )

            eps = drift_innovations[
                transition_offset:
                transition_offset + n_transitions
            ]

            dt = delta_units[
                transition_offset:
                transition_offset + n_transitions
            ]

            increments = (
                tau_skill_drift
                *
                torch.sqrt(dt)
                *
                eps
            )

            cumulative = torch.cumsum(
                increments,
                dim=0,
            )

            states = torch.cat(
                [
                    initial.reshape(1),
                    initial
                    +
                    cumulative,
                ],
                dim=0,
            )

            transition_offset += n_transitions

        state_chunks.append(states)

    result = torch.cat(
        state_chunks,
        dim=0,
    )

    if result.shape[0] != NUM_SKILL_STATES:
        raise RuntimeError(
            "Dynamic skill reconstruction produced the wrong number of states."
        )

    return result


# ================================================================
# 24. SPARSE REDUCTION HELPERS
# ================================================================

def scatter_game_sum(
    game_idx: torch.Tensor,
    values: torch.Tensor,
    num_games: int,
) -> torch.Tensor:

    output = torch.zeros(
        num_games,
        dtype=values.dtype,
        device=values.device,
    )

    output.index_add_(
        0,
        game_idx,
        values,
    )

    return output


def telemetry_opponent_skill(
    data: dict,
    skill_state_padded: torch.Tensor,
) -> torch.Tensor:

    num_tele = int(
        data["telemetry"].shape[0]
    )

    output = torch.zeros(
        num_tele,
        dtype=skill_state_padded.dtype,
        device=skill_state_padded.device,
    )

    contributions = (
        data[
            "tele_opp_weight"
        ]
        *
        skill_state_padded[
            data[
                "tele_opp_skill_state_idx"
            ]
        ]
    )

    output.index_add_(
        0,
        data[
            "tele_opp_obs_idx"
        ],
        contributions,
    )

    return output


def participant_opponent_skill(
    data: dict,
    skill_state_padded: torch.Tensor,
) -> torch.Tensor:
    """
    Participation-weighted opponent persistent skill for each
    participant-game observation.
    """

    num_participants = int(
        data[
            "participant_game_idx"
        ].shape[0]
    )

    output = torch.zeros(
        num_participants,
        dtype=skill_state_padded.dtype,
        device=skill_state_padded.device,
    )

    if data[
        "participant_opp_obs_idx"
    ].numel() == 0:
        return output

    contributions = (
        data[
            "participant_opp_weight"
        ]
        *
        skill_state_padded[
            data[
                "participant_opp_skill_state_idx"
            ]
        ]
    )

    output.index_add_(
        0,
        data[
            "participant_opp_obs_idx"
        ],
        contributions,
    )

    return output


def compute_player_mean_opponent_difficulty(
    data: dict,
    skill_state_padded: torch.Tensor,
) -> torch.Tensor:
    """
    Participation-weighted mean opponent strength for each fitted
    player, reconstructed from the current posterior skill draw.

    Index 0 is the unknown player and remains fixed at zero.
    """

    opponent_skill = participant_opponent_skill(
        data,
        skill_state_padded,
    )

    player_idx = data[
        "participant_player_idx"
    ]

    weights = data[
        "participant_signed_weight"
    ].abs()

    weighted_sum = torch.zeros(
        data["num_players"] + 1,
        dtype=skill_state_padded.dtype,
        device=skill_state_padded.device,
    )

    total_weight = torch.zeros_like(
        weighted_sum
    )

    weighted_sum.index_add_(
        0,
        player_idx,
        weights
        *
        opponent_skill,
    )

    total_weight.index_add_(
        0,
        player_idx,
        weights,
    )

    mean_difficulty = (
        weighted_sum
        /
        total_weight.clamp_min(
            1e-8
        )
    )

    mean_difficulty[0] = 0.0

    return mean_difficulty


# ================================================================
# 25. BAYESIAN GENERATIVE MODEL
# ================================================================

def bayesian_halo_dynamic_model(
    data: dict,
):

    P = data["num_players"]
    M = data["num_modes"]
    S = data["num_series"]

    K = STYLE_DIM
    G = GENERAL_TELEMETRY_DIM

    tau_initial_skill = pyro.sample(
        "tau_initial_skill",
        dist.HalfNormal(
            torch.tensor(
                0.5,
                device=device,
            )
        ),
    )

    initial_skill_raw = pyro.sample(
        "initial_skill_raw",
        dist.Normal(
            torch.tensor(
                0.0,
                device=device,
            ),
            tau_initial_skill,
        )
        .expand([P])
        .to_event(1),
    )

    initial_skill_core = (
        initial_skill_raw
        -
        initial_skill_raw.mean()
    )

    tau_skill_drift = pyro.sample(
        "tau_skill_drift",
        dist.HalfNormal(
            torch.tensor(
                DRIFT_PRIOR_SCALE,
                device=device,
            )
        ),
    )

    drift_innovations = pyro.sample(
        "skill_drift_innovations",
        dist.Normal(
            torch.tensor(
                0.0,
                device=device,
            ),
            torch.tensor(
                1.0,
                device=device,
            ),
        )
        .expand(
            [NUM_SKILL_TRANSITIONS]
        )
        .to_event(1),
    )

    skill_state_core = reconstruct_dynamic_skill(
        initial_skill_core,
        tau_skill_drift,
        drift_innovations,
    )

    skill_state = pad_unknown_vector(
        skill_state_core
    )

    if USE_PLAYER_SERIES_FORM:

        # --------------------------------------------------------
        # Population-average stationary form scale
        # --------------------------------------------------------

        tau_form = pyro.sample(
            "tau_form",
            dist.HalfNormal(
                torch.tensor(
                    FORM_PRIOR_SCALE,
                    device=device,
                )
            ),
        )

        # --------------------------------------------------------
        # Shared stationary OU form scale
        # --------------------------------------------------------
        #
        # Do NOT give each player an unconstrained latent form scale.
        # Player-specific volatility is estimated robustly after
        # inference from the posterior form trajectory.
        # --------------------------------------------------------

        state_form_scale = tau_form.expand(
            [NUM_SKILL_STATES]
        )

        # --------------------------------------------------------
        # Continuous-time form decay timescale
        # --------------------------------------------------------
        #
        # This is the OU e-folding time, not the half-life.
        # --------------------------------------------------------

        form_decay_days = pyro.sample(
            "form_decay_days",
            dist.LogNormal(
                torch.tensor(
                    math.log(
                        FORM_DECAY_MEDIAN_DAYS
                    ),
                    device=device,
                ),
                torch.tensor(
                    FORM_DECAY_LOG_SD,
                    device=device,
                ),
            ),
        )

        # --------------------------------------------------------
        # Sample actual historical form states.
        #
        # We use the stationary marginal Normal as the base sample
        # distribution, then replace the independent transition
        # factors with the exact OU conditional densities via a
        # log-density correction below.
        #
        # This gives the exact OU prior without a slow Python
        # recurrence through ~20k states on every SVI step.
        # --------------------------------------------------------

        form_core = pyro.sample(
            "form",
            dist.Normal(
                torch.zeros(
                    NUM_SKILL_STATES,
                    dtype=torch.float32,
                    device=device,
                ),
                state_form_scale,
            )
            .to_event(1),
        )

        transition_current_rows = state_system[
            "transition_current_rows"
        ]

        transition_previous_rows = state_system[
            "transition_previous_rows"
        ]

        transition_delta_days = state_system[
            "transition_delta_days"
        ]

        current_form = form_core[
            transition_current_rows
        ]

        previous_form = form_core[
            transition_previous_rows
        ]

        transition_scale = state_form_scale[
            transition_current_rows
        ]

        rho = torch.exp(
            -
            transition_delta_days
            /
            form_decay_days
        )

        innovation_variance_fraction = (
            1.0
            -
            rho.pow(2)
        ).clamp_min(
            FORM_TRANSITION_MIN_VARIANCE
        )

        innovation_scale = (
            transition_scale
            *
            torch.sqrt(
                innovation_variance_fraction
            )
        )

        target_transition_log_prob = (
            dist.Normal(
                rho
                *
                previous_form,
                innovation_scale,
            )
            .log_prob(
                current_form
            )
        )

        independent_base_log_prob = (
            dist.Normal(
                torch.zeros_like(
                    current_form
                ),
                transition_scale,
            )
            .log_prob(
                current_form
            )
        )

        pyro.factor(
            "form_ou_transition_correction",
            (
                target_transition_log_prob
                -
                independent_base_log_prob
            ).sum(),
        )

    else:

        tau_form = torch.tensor(
            0.0,
            device=device,
        )

        form_decay_days = torch.tensor(
            FORM_DECAY_MEDIAN_DAYS,
            device=device,
        )

        form_core = torch.zeros(
            NUM_SKILL_STATES,
            dtype=torch.float32,
            device=device,
        )

    form = pad_unknown_vector(
        form_core
    )

    # ============================================================
    # PLAYER RESPONSE TO STRONGER/WEAKER-THAN-USUAL OPPOSITION
    # ============================================================

    if USE_DIFFICULTY_RESPONSE:

        tau_difficulty_response = pyro.sample(
            "tau_difficulty_response",
            dist.HalfNormal(
                torch.tensor(
                    DIFFICULTY_RESPONSE_PRIOR_SCALE,
                    device=device,
                )
            ),
        )

        difficulty_response_raw = pyro.sample(
            "difficulty_response_raw",
            dist.Normal(
                torch.tensor(
                    0.0,
                    device=device,
                ),
                tau_difficulty_response,
            )
            .expand([P])
            .to_event(1),
        )

        difficulty_response_core = (
            difficulty_response_raw
            -
            difficulty_response_raw.mean()
        )

    else:

        tau_difficulty_response = torch.tensor(
            0.0,
            dtype=torch.float32,
            device=device,
        )

        difficulty_response_core = torch.zeros(
            P,
            dtype=torch.float32,
            device=device,
        )

    difficulty_response = pad_unknown_vector(
        difficulty_response_core
    )

    player_mean_difficulty = (
        compute_player_mean_opponent_difficulty(
            data,
            skill_state,
        )
    )

    tau_style = pyro.sample(
        "tau_style",
        dist.HalfNormal(
            torch.tensor(
                0.5,
                device=device,
            )
        ),
    )

    style_raw = pyro.sample(
        "style_raw",
        dist.Normal(
            torch.tensor(
                0.0,
                device=device,
            ),
            tau_style,
        )
        .expand(
            [P, K]
        )
        .to_event(2),
    )

    style_core = double_center_style(
        style_raw
    )

    style = pad_unknown_matrix(
        style_core
    )

    tau_mode_fit = pyro.sample(
        "tau_mode_fit",
        dist.HalfNormal(
            torch.tensor(
                0.25,
                device=device,
            )
        ),
    )

    mode_pref_raw = pyro.sample(
        "mode_pref_raw",
        dist.Normal(
            torch.tensor(
                0.0,
                device=device,
            ),
            tau_mode_fit,
        )
        .expand(
            [M, K]
        )
        .to_event(2),
    )

    mode_pref_core = (
        mode_pref_raw
        -
        mode_pref_raw.mean(
            dim=0,
            keepdim=True,
        )
    )

    mode_pref = pad_unknown_matrix(
        mode_pref_core
    )

    tau_chemistry = pyro.sample(
        "tau_chemistry",
        dist.HalfNormal(
            torch.tensor(
                0.15,
                device=device,
            )
        ),
    )

    chemistry_theta = pyro.sample(
        "chemistry_theta",
        dist.Normal(
            torch.tensor(
                0.0,
                device=device,
            ),
            tau_chemistry,
        )
        .expand(
            [NUM_CHEMISTRY_PARAMETERS]
        )
        .to_event(1),
    )

    chemistry_matrix = (
        chemistry_theta
        .view(-1, 1, 1)
        *
        CHEMISTRY_BASIS
    ).sum(dim=0)

    if USE_SERIES_EFFECT:

        tau_series = pyro.sample(
            "tau_series",
            dist.HalfNormal(
                torch.tensor(
                    SERIES_EFFECT_PRIOR_SCALE,
                    device=device,
                )
            ),
        )

        series_effect = pyro.sample(
            "series_effect",
            dist.Normal(
                torch.tensor(
                    0.0,
                    device=device,
                ),
                tau_series,
            )
            .expand([S])
            .to_event(1),
        )

    else:

        series_effect = torch.zeros(
            S,
            dtype=torch.float32,
            device=device,
        )

    participant_game_idx = data[
        "participant_game_idx"
    ]

    participant_skill = skill_state[
        data[
            "participant_skill_state_idx"
        ]
    ]

    participant_form = form[
        data[
            "participant_form_state_idx"
        ]
    ]

    participant_opponent_difficulty = (
        participant_opponent_skill(
            data,
            skill_state,
        )
    )

    participant_centered_difficulty = (
        participant_opponent_difficulty
        -
        player_mean_difficulty[
            data[
                "participant_player_idx"
            ]
        ]
    )

    participant_difficulty_effect = (
        difficulty_response[
            data[
                "participant_player_idx"
            ]
        ]
        *
        participant_centered_difficulty
    )

    participant_performance = (
        participant_skill
        +
        participant_form
        +
        participant_difficulty_effect
    )

    performance_difference = scatter_game_sum(
        participant_game_idx,
        data[
            "participant_signed_weight"
        ]
        *
        participant_performance,
        data["num_games"],
    )

    participant_player_idx = data[
        "participant_player_idx"
    ]

    participant_mode_idx = (
        data["game_mode_idx"][
            participant_game_idx
        ]
    )

    participant_mode_fit = (
        style[
            participant_player_idx
        ]
        *
        mode_pref[
            participant_mode_idx
        ]
    ).sum(dim=1)

    mode_difference = scatter_game_sum(
        participant_game_idx,
        data[
            "participant_signed_weight"
        ]
        *
        participant_mode_fit,
        data["num_games"],
    )

    chemistry_difference = torch.zeros(
        data["num_games"],
        dtype=torch.float32,
        device=device,
    )

    if data[
        "pair_game_idx"
    ].numel() > 0:

        zi = style[
            data[
                "pair_player_i"
            ]
        ]

        zj = style[
            data[
                "pair_player_j"
            ]
        ]

        pair_score = torch.einsum(
            "bi,ij,bj->b",
            zi,
            chemistry_matrix,
            zj,
        )

        pair_contribution = (
            data[
                "pair_sign"
            ]
            *
            data[
                "pair_weight"
            ]
            *
            pair_score
        )

        chemistry_difference.index_add_(
            0,
            data[
                "pair_game_idx"
            ],
            pair_contribution,
        )

    win_logit = (
        performance_difference
        +
        mode_difference
        +
        chemistry_difference
    )

    if USE_SERIES_EFFECT:
        win_logit = (
            win_logit
            +
            series_effect[
                data[
                    "game_series_idx"
                ]
            ]
        )

    with pyro.plate(
        "games",
        data["num_games"],
    ):
        pyro.sample(
            "win_obs",
            dist.Bernoulli(
                logits=win_logit
            ),
            obs=data["win"],
        )

    telemetry_intercept = pyro.sample(
        "telemetry_intercept",
        dist.Normal(
            torch.tensor(
                0.0,
                device=device,
            ),
            torch.tensor(
                0.25,
                device=device,
            ),
        )
        .expand([G])
        .to_event(1),
    )

    tau_mode_telemetry = pyro.sample(
        "tau_mode_telemetry",
        dist.HalfNormal(
            torch.tensor(
                0.5,
                device=device,
            )
        ),
    )

    mode_telemetry_raw = pyro.sample(
        "mode_telemetry_raw",
        dist.Normal(
            torch.tensor(
                0.0,
                device=device,
            ),
            tau_mode_telemetry,
        )
        .expand(
            [M, G]
        )
        .to_event(2),
    )

    mode_telemetry_core = (
        mode_telemetry_raw
        -
        mode_telemetry_raw.mean(
            dim=0,
            keepdim=True,
        )
    )

    mode_telemetry = pad_unknown_matrix(
        mode_telemetry_core
    )

    telemetry_beta = pyro.sample(
        "telemetry_beta",
        dist.LogNormal(
            torch.full(
                [NUM_ABILITY_INDICATORS],
                math.log(0.7),
                device=device,
            ),
            torch.full(
                [NUM_ABILITY_INDICATORS],
                0.35,
                device=device,
            ),
        )
        .to_event(1),
    )

    ability_coefficients = (
        telemetry_beta
        @
        ABILITY_BASIS
    )

    tele_player_idx = data[
        "tele_player_idx"
    ]

    player_performance = (
        skill_state[
            data[
                "tele_skill_state_idx"
            ]
        ]
        +
        form[
            data[
                "tele_form_state_idx"
            ]
        ]
    )

    opponent_skill = telemetry_opponent_skill(
        data,
        skill_state,
    )

    tele_centered_difficulty = (
        opponent_skill
        -
        player_mean_difficulty[
            tele_player_idx
        ]
    )

    tele_difficulty_effect = (
        difficulty_response[
            tele_player_idx
        ]
        *
        tele_centered_difficulty
    )

    relative_performance = (
        player_performance
        +
        tele_difficulty_effect
        -
        opponent_skill
    )

    general_style = style[
        tele_player_idx,
        :GENERAL_TELEMETRY_DIM,
    ]

    telemetry_mu = (
        telemetry_intercept
        +
        mode_telemetry[
            data[
                "tele_mode_idx"
            ]
        ]
        +
        general_style
        +
        relative_performance
        .unsqueeze(-1)
        *
        ability_coefficients
    )

    telemetry_scale = pyro.sample(
        "telemetry_scale",
        dist.HalfNormal(
            torch.full(
                [G],
                0.75,
                device=device,
            )
        )
        .to_event(1),
    )

    telemetry_corr_chol = pyro.sample(
        "telemetry_corr_chol",
        dist.LKJCholesky(
            dim=G,
            concentration=torch.tensor(
                2.0,
                device=device,
            ),
        ),
    )

    base_scale_tril = (
        telemetry_scale
        .unsqueeze(-1)
        *
        telemetry_corr_chol
    )

    telemetry_participation = (
        data[
            "tele_participation"
        ]
        .clamp_min(
            MIN_TELEMETRY_PARTICIPATION
        )
    )

    row_scale_tril = (
        base_scale_tril
        .unsqueeze(0)
        /
        torch.sqrt(
            telemetry_participation
        )
        .view(-1, 1, 1)
    )

    with pyro.plate(
        "telemetry_rows",
        data["telemetry"].shape[0],
    ):
        pyro.sample(
            "telemetry_obs",
            dist.MultivariateStudentT(
                df=torch.tensor(
                    TELEMETRY_DF,
                    device=device,
                ),
                loc=telemetry_mu,
                scale_tril=row_scale_tril,
            ),
            obs=data["telemetry"],
        )

    objective_intercept = pyro.sample(
        "objective_intercept",
        dist.Normal(
            torch.tensor(
                0.0,
                device=device,
            ),
            torch.tensor(
                0.25,
                device=device,
            ),
        ),
    )

    tau_mode_objective = pyro.sample(
        "tau_mode_objective",
        dist.HalfNormal(
            torch.tensor(
                0.5,
                device=device,
            )
        ),
    )

    mode_objective_raw = pyro.sample(
        "mode_objective_raw",
        dist.Normal(
            torch.tensor(
                0.0,
                device=device,
            ),
            tau_mode_objective,
        )
        .expand([M])
        .to_event(1),
    )

    mode_objective_core = centre_objective_modes(
        mode_objective_raw,
        data[
            "objective_active_mode_mask"
        ],
    )

    mode_objective = pad_unknown_vector(
        mode_objective_core
    )

    objective_mu = (
        objective_intercept
        +
        mode_objective[
            data[
                "objective_mode_idx"
            ]
        ]
        +
        style[
            data[
                "objective_player_idx"
            ],
            OBJECTIVE_STYLE_INDEX,
        ]
    )

    objective_sigma = pyro.sample(
        "objective_sigma",
        dist.HalfNormal(
            torch.tensor(
                0.75,
                device=device,
            )
        ),
    )

    objective_row_sigma = (
        objective_sigma
        /
        torch.sqrt(
            data[
                "objective_participation"
            ]
            .clamp_min(
                MIN_TELEMETRY_PARTICIPATION
            )
        )
    )

    with pyro.plate(
        "objective_rows",
        data["objective"].shape[0],
    ):
        pyro.sample(
            "objective_obs",
            dist.StudentT(
                df=torch.tensor(
                    OBJECTIVE_DF,
                    device=device,
                ),
                loc=objective_mu,
                scale=objective_row_sigma,
            ),
            obs=data["objective"],
        )


# ================================================================
# 26. RECONSTRUCT LATENTS FOR PREDICTION
# ================================================================

def reconstruct_latents(
    latent: dict,
    fit_data: dict,
) -> dict:

    initial_skill_core = (
        latent[
            "initial_skill_raw"
        ]
        -
        latent[
            "initial_skill_raw"
        ].mean()
    )

    skill_state_core = reconstruct_dynamic_skill(
        initial_skill_core,
        latent[
            "tau_skill_drift"
        ],
        latent[
            "skill_drift_innovations"
        ],
    )

    skill_state = pad_unknown_vector(
        skill_state_core
    )

    if USE_PLAYER_SERIES_FORM:

        form_core = latent[
            "form"
        ]

        form = pad_unknown_vector(
            form_core
        )

        form_decay_days = latent[
            "form_decay_days"
        ]

    else:

        form_core = torch.zeros(
            NUM_SKILL_STATES,
            dtype=torch.float32,
            device=device,
        )

        form = pad_unknown_vector(
            form_core
        )

        form_decay_days = torch.tensor(
            FORM_DECAY_MEDIAN_DAYS,
            dtype=torch.float32,
            device=device,
        )

    if USE_DIFFICULTY_RESPONSE:

        difficulty_response_core = (
            latent[
                "difficulty_response_raw"
            ]
            -
            latent[
                "difficulty_response_raw"
            ].mean()
        )

    else:

        difficulty_response_core = torch.zeros(
            fit_data[
                "num_players"
            ],
            dtype=torch.float32,
            device=device,
        )

    difficulty_response = pad_unknown_vector(
        difficulty_response_core
    )

    player_mean_difficulty = (
        compute_player_mean_opponent_difficulty(
            fit_data,
            skill_state,
        )
    )

    style_core = double_center_style(
        latent[
            "style_raw"
        ]
    )

    style = pad_unknown_matrix(
        style_core
    )

    mode_pref_raw = latent[
        "mode_pref_raw"
    ]

    mode_pref_core = (
        mode_pref_raw
        -
        mode_pref_raw.mean(
            dim=0,
            keepdim=True,
        )
    )

    mode_pref = pad_unknown_matrix(
        mode_pref_core
    )

    chemistry_matrix = (
        latent[
            "chemistry_theta"
        ]
        .view(-1, 1, 1)
        *
        CHEMISTRY_BASIS
    ).sum(dim=0)

    mode_telemetry_raw = latent[
        "mode_telemetry_raw"
    ]

    mode_telemetry_core = (
        mode_telemetry_raw
        -
        mode_telemetry_raw.mean(
            dim=0,
            keepdim=True,
        )
    )

    mode_telemetry = pad_unknown_matrix(
        mode_telemetry_core
    )

    mode_objective_core = centre_objective_modes(
        latent[
            "mode_objective_raw"
        ],
        fit_data[
            "objective_active_mode_mask"
        ],
    )

    mode_objective = pad_unknown_vector(
        mode_objective_core
    )

    return {
        "initial_skill_core":
            initial_skill_core,

        "skill_state_core":
            skill_state_core,

        "skill_state":
            skill_state,

        "form_core":
            form_core,

        "form":
            form,

        "form_decay_days":
            form_decay_days,

        "difficulty_response_core":
            difficulty_response_core,

        "difficulty_response":
            difficulty_response,

        "player_mean_difficulty":
            player_mean_difficulty,

        "style_core":
            style_core,

        "style":
            style,

        "mode_pref_core":
            mode_pref_core,

        "mode_pref":
            mode_pref,

        "chemistry_matrix":
            chemistry_matrix,

        "telemetry_intercept":
            latent[
                "telemetry_intercept"
            ],

        "mode_telemetry":
            mode_telemetry,

        "telemetry_beta":
            latent[
                "telemetry_beta"
            ],

        "objective_intercept":
            latent[
                "objective_intercept"
            ],

        "mode_objective":
            mode_objective,
    }


# ================================================================
# 27. STRICT PROSPECTIVE PREDICTION
# ================================================================

@torch.no_grad()
def predict_prospective_from_latent(
    latent: dict,
    fit_data: dict,
    eval_data: dict,
) -> dict:

    p = reconstruct_latents(
        latent,
        fit_data,
    )

    skill_state = p[
        "skill_state"
    ]

    style = p[
        "style"
    ]

    mode_pref = p[
        "mode_pref"
    ]

    chemistry_matrix = p[
        "chemistry_matrix"
    ]

    participant_game_idx = eval_data[
        "participant_game_idx"
    ]

    participant_skill = skill_state[
        eval_data[
            "participant_skill_state_idx"
        ]
    ]

    if USE_PLAYER_SERIES_FORM:

        participant_form_retention = torch.exp(
            -
            eval_data[
                "participant_form_delta_days"
            ]
            /
            p[
                "form_decay_days"
            ]
        )

        participant_expected_form = (
            p[
                "form"
            ][
                eval_data[
                    "participant_form_state_idx"
                ]
            ]
            *
            participant_form_retention
        )

    else:

        participant_expected_form = torch.zeros_like(
            participant_skill
        )

    participant_opponent_difficulty = (
        participant_opponent_skill(
            eval_data,
            skill_state,
        )
    )

    participant_centered_difficulty = (
        participant_opponent_difficulty
        -
        p[
            "player_mean_difficulty"
        ][
            eval_data[
                "participant_player_idx"
            ]
        ]
    )

    participant_difficulty_effect = (
        p[
            "difficulty_response"
        ][
            eval_data[
                "participant_player_idx"
            ]
        ]
        *
        participant_centered_difficulty
    )

    participant_expected_performance = (
        participant_skill
        +
        participant_expected_form
        +
        participant_difficulty_effect
    )

    performance_difference = scatter_game_sum(
        participant_game_idx,
        eval_data[
            "participant_signed_weight"
        ]
        *
        participant_expected_performance,
        eval_data[
            "num_games"
        ],
    )

    participant_mode_idx = (
        eval_data[
            "game_mode_idx"
        ][
            participant_game_idx
        ]
    )

    participant_mode_fit = (
        style[
            eval_data[
                "participant_player_idx"
            ]
        ]
        *
        mode_pref[
            participant_mode_idx
        ]
    ).sum(dim=1)

    mode_difference = scatter_game_sum(
        participant_game_idx,
        eval_data[
            "participant_signed_weight"
        ]
        *
        participant_mode_fit,
        eval_data[
            "num_games"
        ],
    )

    chemistry_difference = torch.zeros(
        eval_data[
            "num_games"
        ],
        dtype=torch.float32,
        device=device,
    )

    if eval_data[
        "pair_game_idx"
    ].numel() > 0:

        zi = style[
            eval_data[
                "pair_player_i"
            ]
        ]

        zj = style[
            eval_data[
                "pair_player_j"
            ]
        ]

        pair_score = torch.einsum(
            "bi,ij,bj->b",
            zi,
            chemistry_matrix,
            zj,
        )

        chemistry_difference.index_add_(
            0,
            eval_data[
                "pair_game_idx"
            ],
            eval_data[
                "pair_sign"
            ]
            *
            eval_data[
                "pair_weight"
            ]
            *
            pair_score,
        )

    win_logit = (
        performance_difference
        +
        mode_difference
        +
        chemistry_difference
    )

    opponent_skill = telemetry_opponent_skill(
        eval_data,
        skill_state,
    )

    own_skill = skill_state[
        eval_data[
            "tele_skill_state_idx"
        ]
    ]

    if USE_PLAYER_SERIES_FORM:

        tele_form_retention = torch.exp(
            -
            eval_data[
                "tele_form_delta_days"
            ]
            /
            p[
                "form_decay_days"
            ]
        )

        own_expected_form = (
            p[
                "form"
            ][
                eval_data[
                    "tele_form_state_idx"
                ]
            ]
            *
            tele_form_retention
        )

    else:

        own_expected_form = torch.zeros_like(
            own_skill
        )

    tele_centered_difficulty = (
        opponent_skill
        -
        p[
            "player_mean_difficulty"
        ][
            eval_data[
                "tele_player_idx"
            ]
        ]
    )

    tele_difficulty_effect = (
        p[
            "difficulty_response"
        ][
            eval_data[
                "tele_player_idx"
            ]
        ]
        *
        tele_centered_difficulty
    )

    relative_performance = (
        own_skill
        +
        own_expected_form
        +
        tele_difficulty_effect
        -
        opponent_skill
    )

    ability_coefficients = (
        p[
            "telemetry_beta"
        ]
        @
        ABILITY_BASIS
    )

    telemetry_mu = (
        p[
            "telemetry_intercept"
        ]
        +
        p[
            "mode_telemetry"
        ][
            eval_data[
                "tele_mode_idx"
            ]
        ]
        +
        style[
            eval_data[
                "tele_player_idx"
            ],
            :GENERAL_TELEMETRY_DIM,
        ]
        +
        relative_performance
        .unsqueeze(-1)
        *
        ability_coefficients
    )

    objective_mu = (
        p[
            "objective_intercept"
        ]
        +
        p[
            "mode_objective"
        ][
            eval_data[
                "objective_mode_idx"
            ]
        ]
        +
        style[
            eval_data[
                "objective_player_idx"
            ],
            OBJECTIVE_STYLE_INDEX,
        ]
    )

    return {
        "win_logit":
            win_logit,

        "telemetry_mu":
            telemetry_mu,

        "objective_mu":
            objective_mu,
    }


# ================================================================
# 28. VALIDATION METRICS
# ================================================================

@torch.no_grad()
def evaluate_median_posterior(
    guide,
    fit_data: dict,
    eval_data: dict,
) -> dict:

    latent = guide.median(
        fit_data
    )

    predictions = predict_prospective_from_latent(
        latent,
        fit_data,
        eval_data,
    )

    logits = predictions[
        "win_logit"
    ]

    probabilities = torch.sigmoid(
        logits
    )

    target = eval_data[
        "win"
    ]

    bce = F.binary_cross_entropy_with_logits(
        logits,
        target,
    ).item()

    brier = (
        probabilities
        -
        target
    ).pow(2).mean().item()

    accuracy = (
        (
            probabilities >= 0.5
        )
        ==
        (
            target >= 0.5
        )
    ).float().mean().item()

    telemetry_error = (
        predictions[
            "telemetry_mu"
        ]
        -
        eval_data[
            "telemetry"
        ]
    )

    telemetry_rmse_std = (
        telemetry_error
        .pow(2)
        .mean()
        .sqrt()
        .item()
    )

    telemetry_mae_std = (
        telemetry_error
        .abs()
        .mean(dim=0)
        .cpu()
        .numpy()
    )

    telemetry_mae_original = (
        telemetry_mae_std
        *
        telemetry_std
    )

    objective_error = (
        predictions[
            "objective_mu"
        ]
        -
        eval_data[
            "objective"
        ]
    )

    objective_rmse_std = (
        objective_error
        .pow(2)
        .mean()
        .sqrt()
        .item()
    )

    objective_mae_original = (
        objective_error
        .abs()
        .mean()
        .item()
        *
        objective_std
    )

    return {
        "win_bce": bce,
        "brier": brier,
        "accuracy": accuracy,
        "telemetry_rmse_std": telemetry_rmse_std,
        "telemetry_mae_original": telemetry_mae_original,
        "objective_rmse_std": objective_rmse_std,
        "objective_mae_original": objective_mae_original,
    }


# ================================================================
# 29. VARIATIONAL POSTERIOR
# ================================================================

pyro.clear_param_store()

guide = AutoLowRankMultivariateNormal(
    bayesian_halo_dynamic_model,
    rank=VI_RANK,
    init_loc_fn=init_to_feasible,
    init_scale=0.05,
)

optimizer = ClippedAdam(
    {
        "lr": VI_LR,
        "clip_norm": 10.0,
        "lrd": 0.9998,
    }
)

svi = SVI(
    model=bayesian_halo_dynamic_model,
    guide=guide,
    optim=optimizer,
    loss=Trace_ELBO(
        num_particles=1
    ),
)


# ================================================================
# 30. TRAINING
# ================================================================

loss_history = []

num_display_observations = (
    fit_data["win"].shape[0]
    +
    fit_data["telemetry"].shape[0]
    +
    fit_data["objective"].shape[0]
)

best_val_bce = float("inf")
best_val_step = None
best_param_state = None


def snapshot_param_store() -> dict:
    """
    Snapshot the unconstrained tensors currently owned by Pyro's
    ParamStore.

    We store cloned tensor values rather than replacing the entire
    ParamStore later. AutoGuides can retain references to the existing
    parameter tensors, so in-place restoration is safer.
    """

    state = (
        pyro.get_param_store()
        .get_state()
    )

    return {
        name:
            value.detach().clone()
        for name, value
        in state[
            "params"
        ].items()
    }


def restore_param_store_inplace(
    snapshot: dict,
) -> None:
    """
    Restore saved parameter values without replacing tensor objects.
    """

    current_state = (
        pyro.get_param_store()
        .get_state()
    )

    with torch.no_grad():

        for name, best_value in (
            snapshot.items()
        ):

            if name not in current_state[
                "params"
            ]:

                raise KeyError(
                    f"Current ParamStore is missing "
                    f"saved parameter {name!r}."
                )

            current_state[
                "params"
            ][
                name
            ].copy_(
                best_value
            )


for step in range(
    1,
    VI_STEPS + 1,
):

    loss = svi.step(
        fit_data
    )

    loss_history.append(
        loss
    )

    if (
        step == 1
        or
        step % PRINT_EVERY == 0
    ):
        print(
            f"Step {step:5d} | "
            f"negative ELBO / observation "
            f"{loss / num_display_observations:.5f}"
        )

    if (
        not FINAL_FIT
        and
        step % VAL_EVERY == 0
    ):

        metrics = evaluate_median_posterior(
            guide,
            fit_data,
            val_data,
        )

        print(
            f"    val BCE "
            f"{metrics['win_bce']:.4f} | "
            f"Brier "
            f"{metrics['brier']:.4f} | "
            f"acc "
            f"{metrics['accuracy']:.3f} | "
            f"tele RMSE(std) "
            f"{metrics['telemetry_rmse_std']:.4f} | "
            f"objective RMSE(std) "
            f"{metrics['objective_rmse_std']:.4f}"
        )

        if metrics[
            "win_bce"
        ] < best_val_bce:

            best_val_bce = metrics[
                "win_bce"
            ]

            best_val_step = step

            best_param_state = (
                snapshot_param_store()
            )

            print(
                f"    -> new best posterior "
                f"(BCE={best_val_bce:.5f})"
            )


# ================================================================
# 31. RESTORE BEST DEVELOPMENT CHECKPOINT
# ================================================================

if not FINAL_FIT:

    if best_param_state is None:
        raise RuntimeError(
            "No validation checkpoint was saved. Check VAL_EVERY <= VI_STEPS."
        )

    print()
    print(
        f"Restoring best validation posterior "
        f"from step {best_val_step} "
        f"(BCE={best_val_bce:.5f})"
    )

    restore_param_store_inplace(
        best_param_state
    )


# ================================================================
# 32. FINAL DEVELOPMENT VALIDATION
# ================================================================

if not FINAL_FIT:

    final_val_metrics = evaluate_median_posterior(
        guide,
        fit_data,
        val_data,
    )

    if abs(
        final_val_metrics[
            "win_bce"
        ]
        -
        best_val_bce
    ) > 1e-5:

        raise RuntimeError(
            "Best-checkpoint restoration failed: "
            f"expected BCE {best_val_bce:.6f}, "
            f"got {final_val_metrics['win_bce']:.6f}."
        )

    print()
    print("Final prospective validation:")
    print(
        f"Win BCE:             "
        f"{final_val_metrics['win_bce']:.5f}"
    )
    print(
        f"Brier:               "
        f"{final_val_metrics['brier']:.5f}"
    )
    print(
        f"Accuracy:            "
        f"{final_val_metrics['accuracy']:.5f}"
    )
    print(
        f"Telemetry RMSE(std): "
        f"{final_val_metrics['telemetry_rmse_std']:.5f}"
    )
    print(
        f"Objective RMSE(std): "
        f"{final_val_metrics['objective_rmse_std']:.5f}"
    )

    print()
    print("Per-feature telemetry MAE:")

    for name, mae in zip(
        GENERAL_TELEMETRY_COLS,
        final_val_metrics[
            "telemetry_mae_original"
        ],
    ):
        print(
            f"{name:28s}: "
            f"{mae:.4f}"
        )

    print(
        f"\nObjectiveFraction MAE: "
        f"{final_val_metrics['objective_mae_original']:.5f}"
    )


# ================================================================
# 33. DRAW JOINT POSTERIOR SAMPLES
# ================================================================

initial_skill_samples = []
skill_state_samples = []
form_samples = []
style_samples = []
mode_pref_samples = []
beta_samples = []

difficulty_response_samples = []
player_mean_difficulty_samples = []

telemetry_intercept_samples = []
mode_telemetry_samples = []
objective_intercept_samples = []
mode_objective_samples = []

tau_initial_skill_samples = []
tau_skill_drift_samples = []
tau_form_samples = []
form_decay_days_samples = []
tau_style_samples = []
tau_chemistry_samples = []
tau_difficulty_response_samples = []
tau_series_samples = []

print()
print(
    f"Drawing {POSTERIOR_SAMPLES:,} posterior samples..."
)

with torch.no_grad():

    for sample_index in range(
        POSTERIOR_SAMPLES
    ):

        latent = guide(
            fit_data
        )

        p = reconstruct_latents(
            latent,
            fit_data,
        )

        initial_skill_samples.append(
            p[
                "initial_skill_core"
            ].cpu()
        )

        skill_state_samples.append(
            p[
                "skill_state_core"
            ].cpu()
        )

        if USE_PLAYER_SERIES_FORM:

            form_samples.append(
                p[
                    "form_core"
                ].cpu()
            )

            tau_form_samples.append(
                latent[
                    "tau_form"
                ].cpu()
            )

            form_decay_days_samples.append(
                latent[
                    "form_decay_days"
                ].cpu()
            )

        style_samples.append(
            p[
                "style_core"
            ].cpu()
        )

        mode_pref_samples.append(
            p[
                "mode_pref_core"
            ].cpu()
        )

        beta_samples.append(
            latent[
                "telemetry_beta"
            ].cpu()
        )

        difficulty_response_samples.append(
            p[
                "difficulty_response_core"
            ].cpu()
        )

        player_mean_difficulty_samples.append(
            p[
                "player_mean_difficulty"
            ][1:].cpu()
        )

        telemetry_intercept_samples.append(
            p[
                "telemetry_intercept"
            ].cpu()
        )

        mode_telemetry_samples.append(
            p[
                "mode_telemetry"
            ][1:].cpu()
        )

        objective_intercept_samples.append(
            p[
                "objective_intercept"
            ].cpu()
        )

        mode_objective_samples.append(
            p[
                "mode_objective"
            ][1:].cpu()
        )

        tau_initial_skill_samples.append(
            latent[
                "tau_initial_skill"
            ].cpu()
        )

        tau_skill_drift_samples.append(
            latent[
                "tau_skill_drift"
            ].cpu()
        )

        tau_style_samples.append(
            latent[
                "tau_style"
            ].cpu()
        )

        tau_chemistry_samples.append(
            latent[
                "tau_chemistry"
            ].cpu()
        )

        if USE_DIFFICULTY_RESPONSE:
            tau_difficulty_response_samples.append(
                latent[
                    "tau_difficulty_response"
                ].cpu()
            )

        if USE_SERIES_EFFECT:
            tau_series_samples.append(
                latent[
                    "tau_series"
                ].cpu()
            )

        if (
            sample_index + 1
        ) % 250 == 0:
            print(
                f"  {sample_index + 1:,}"
                f"/"
                f"{POSTERIOR_SAMPLES:,}"
            )


initial_skill_samples = (
    torch.stack(
        initial_skill_samples,
        dim=0,
    )
    .numpy()
)

skill_state_samples = (
    torch.stack(
        skill_state_samples,
        dim=0,
    )
    .numpy()
)

style_samples = (
    torch.stack(
        style_samples,
        dim=0,
    )
    .numpy()
)

mode_pref_samples = (
    torch.stack(
        mode_pref_samples,
        dim=0,
    )
    .numpy()
)

beta_samples = (
    torch.stack(
        beta_samples,
        dim=0,
    )
    .numpy()
)

difficulty_response_samples = (
    torch.stack(
        difficulty_response_samples,
        dim=0,
    )
    .numpy()
)

player_mean_difficulty_samples = (
    torch.stack(
        player_mean_difficulty_samples,
        dim=0,
    )
    .numpy()
)

telemetry_intercept_samples = (
    torch.stack(
        telemetry_intercept_samples,
        dim=0,
    )
    .numpy()
)

mode_telemetry_samples = (
    torch.stack(
        mode_telemetry_samples,
        dim=0,
    )
    .numpy()
)

objective_intercept_samples = (
    torch.stack(
        objective_intercept_samples,
        dim=0,
    )
    .numpy()
    .reshape(-1)
)

mode_objective_samples = (
    torch.stack(
        mode_objective_samples,
        dim=0,
    )
    .numpy()
)

if USE_PLAYER_SERIES_FORM:

    form_samples = (
        torch.stack(
            form_samples,
            dim=0,
        )
        .numpy()
    )

    tau_skill_drift_samples_np = (
        torch.stack(
            tau_skill_drift_samples,
            dim=0,
        )
        .numpy()
        .reshape(-1)
    )

    tau_form_samples_np = (
        torch.stack(
            tau_form_samples,
            dim=0,
        )
        .numpy()
        .reshape(-1)
    )

    form_decay_days_samples_np = (
        torch.stack(
            form_decay_days_samples,
            dim=0,
        )
        .numpy()
        .reshape(-1)
    )

else:

    form_samples = np.zeros(
        (
            POSTERIOR_SAMPLES,
            NUM_SKILL_STATES,
        ),
        dtype=np.float32,
    )

    tau_skill_drift_samples_np = (
        torch.stack(
            tau_skill_drift_samples,
            dim=0,
        )
        .numpy()
        .reshape(-1)
    )

    tau_form_samples_np = np.zeros(
        POSTERIOR_SAMPLES,
        dtype=np.float32,
    )

    form_decay_days_samples_np = np.full(
        POSTERIOR_SAMPLES,
        FORM_DECAY_MEDIAN_DAYS,
        dtype=np.float32,
    )


# ================================================================
# 34. CURRENT PLAYER STATE PER PLAYER
# ================================================================

idx_to_xuid = {
    idx:
        xuid
    for xuid, idx
    in player_to_idx.items()
}

xuid_to_player_row = {
    xuid:
        idx - 1
    for xuid, idx
    in player_to_idx.items()
}

current_state_rows = np.asarray(
    [
        state_system[
            "last_state_by_xuid"
        ][
            idx_to_xuid[
                player_idx
            ]
        ]
        -
        1
        for player_idx
        in range(
            1,
            NUM_PLAYERS + 1,
        )
    ],
    dtype=np.int64,
)

first_state_rows = np.asarray(
    [
        state_system[
            "first_state_by_xuid"
        ][
            idx_to_xuid[
                player_idx
            ]
        ]
        -
        1
        for player_idx
        in range(
            1,
            NUM_PLAYERS + 1,
        )
    ],
    dtype=np.int64,
)

last_state_time_seconds = np.asarray(
    [
        state_system[
            "last_state_time_by_xuid"
        ][
            idx_to_xuid[
                player_idx
            ]
        ]
        for player_idx
        in range(
            1,
            NUM_PLAYERS + 1,
        )
    ],
    dtype=np.float64,
)

fit_reference_time_seconds = float(
    fit_df[
        "_StartedAtSeconds"
    ].max()
)

days_since_last_series = np.maximum(
    0.0,
    (
        fit_reference_time_seconds
        -
        last_state_time_seconds
    )
    /
    86400.0
    +
    PERFORMANCE_FORECAST_EXTRA_DAYS,
)

current_skill_samples = skill_state_samples[
    :,
    current_state_rows,
]

first_skill_state_samples = skill_state_samples[
    :,
    first_state_rows,
]

current_population_mean_samples = (
    current_skill_samples.mean(
        axis=1,
        keepdims=True,
    )
)

current_centered_skill_samples = (
    current_skill_samples
    -
    current_population_mean_samples
)

current_skill_mean = (
    current_centered_skill_samples.mean(
        axis=0
    )
)

current_population_sd = float(
    np.std(
        current_skill_mean
    )
)

if current_population_sd < 1e-8:
    current_population_sd = 1.0

RATING_SCALE = (
    100.0
    /
    current_population_sd
)


# ================================================================
# NEXT-SERIES FORM / PERFORMANCE FORECAST
# ================================================================
#
# Forecast reference:
#
#   end of the fitted data window
#   + PERFORMANCE_FORECAST_EXTRA_DAYS
#
# This deliberately does NOT use validation observations.
#
# Expected form:
#
#   E[f_future | f_last]
#       =
#   exp(-dt / decay) * f_last
#
# The predictive samples additionally draw:
#
#   - unobserved persistent-skill drift since the last fitted series
#   - OU form innovation since the last fitted series
#
# PerformanceVolatility is a different quantity: it is the player's
# stationary short-term form SD sigma_form_i, expressed in rating
# points. That is intended as the intrinsic consistency/volatility
# metric on the leaderboard.
# ================================================================

last_observed_form_samples = (
    form_samples[
        :,
        current_state_rows,
    ]
)

form_retention_samples = np.exp(
    -
    days_since_last_series[
        None,
        :
    ]
    /
    np.maximum(
        form_decay_days_samples_np[
            :,
            None,
        ],
        1e-8,
    )
)

expected_form_at_forecast_samples = (
    form_retention_samples
    *
    last_observed_form_samples
)

current_form_rating_samples = (
    RATING_SCALE
    *
    expected_form_at_forecast_samples
)

current_form_mean = (
    current_form_rating_samples.mean(
        axis=0
    )
)

current_form_sigma = (
    current_form_rating_samples.std(
        axis=0,
        ddof=1,
    )
)

form_retention_mean = (
    form_retention_samples.mean(
        axis=0
    )
)


# ------------------------------------------------
# Robust player-specific performance volatility
# ------------------------------------------------
#
# The primary OU model uses one population tau_form. We derive the
# leaderboard volatility from the posterior historical form trajectory
# of each player, then shrink its variance toward the population form
# variance:
#
#   v_i^2
#       =
#   ((n_i - 1) * s_i^2 + nu0 * tau_form^2)
#   /
#   ((n_i - 1) + nu0)
#
# This is evaluated independently for every posterior draw. Therefore
# established players are driven by their actual inferred variation,
# while one/few-series players revert toward the population volatility
# instead of exploding to thousands of rating points.
# ------------------------------------------------

performance_volatility_samples = np.empty(
    (
        POSTERIOR_SAMPLES,
        NUM_PLAYERS,
    ),
    dtype=np.float32,
)

global_form_volatility_rating_samples = (
    RATING_SCALE
    *
    tau_form_samples_np
)

state_offset = 0

for player_row, n_states in enumerate(
    state_system[
        "player_state_lengths"
    ]
):

    n_states = int(
        n_states
    )

    player_form_rating_samples = (
        RATING_SCALE
        *
        form_samples[
            :,
            state_offset:
            state_offset + n_states,
        ]
    )

    if n_states >= 2:

        historical_variance_samples = (
            player_form_rating_samples.var(
                axis=1,
                ddof=1,
            )
        )

        historical_df = float(
            n_states - 1
        )

    else:

        historical_variance_samples = np.zeros(
            POSTERIOR_SAMPLES,
            dtype=np.float32,
        )

        historical_df = 0.0

    prior_df = float(
        FORM_VOLATILITY_PRIOR_SERIES
    )

    shrunk_variance_samples = (
        historical_df
        *
        historical_variance_samples
        +
        prior_df
        *
        global_form_volatility_rating_samples ** 2
    ) / (
        historical_df
        +
        prior_df
    )

    performance_volatility_samples[
        :,
        player_row,
    ] = np.sqrt(
        np.maximum(
            shrunk_variance_samples,
            0.0,
        )
    )

    state_offset += n_states


if state_offset != NUM_SKILL_STATES:

    raise RuntimeError(
        "Player volatility state slicing did not consume "
        "all dynamic form states."
    )


performance_volatility_mean = (
    performance_volatility_samples.mean(
        axis=0
    )
)

performance_volatility_sigma = (
    performance_volatility_samples.std(
        axis=0,
        ddof=1,
    )
)


# ------------------------------------------------
# Expected next-series performance mean
# ------------------------------------------------

expected_next_performance_rating_samples = (
    1500.0
    +
    RATING_SCALE
    *
    (
        current_skill_samples
        +
        expected_form_at_forecast_samples
        -
        current_population_mean_samples
    )
)

expected_next_performance_rating = (
    expected_next_performance_rating_samples.mean(
        axis=0
    )
)


# ------------------------------------------------
# Opposition-difficulty response
# ------------------------------------------------
#
# The slope c_i is unchanged by the common latent->rating rescaling:
#
#     rating performance effect
#         =
#     c_i * opponent rating difference.
# ------------------------------------------------

difficulty_response_per100_samples = (
    100.0
    *
    difficulty_response_samples
)

difficulty_response_per100_mean = (
    difficulty_response_per100_samples.mean(
        axis=0
    )
)

difficulty_response_per100_sigma = (
    difficulty_response_per100_samples.std(
        axis=0,
        ddof=1,
    )
)

difficulty_response_per100_lower95 = np.quantile(
    difficulty_response_per100_samples,
    0.025,
    axis=0,
)

difficulty_response_per100_upper95 = np.quantile(
    difficulty_response_per100_samples,
    0.975,
    axis=0,
)

difficulty_response_p_positive = (
    difficulty_response_samples
    >
    0.0
).mean(
    axis=0
)

typical_opponent_rating_samples = (
    1500.0
    +
    RATING_SCALE
    *
    (
        player_mean_difficulty_samples
        -
        current_population_mean_samples
    )
)

typical_opponent_rating_mean = (
    typical_opponent_rating_samples.mean(
        axis=0
    )
)

typical_opponent_rating_sigma = (
    typical_opponent_rating_samples.std(
        axis=0,
        ddof=1,
    )
)


# ------------------------------------------------
# Full posterior-predictive next-series distribution
# ------------------------------------------------

forecast_rng = np.random.default_rng(
    SEED
    +
    20260828
)

skill_drift_sd_samples = (
    tau_skill_drift_samples_np[
        :,
        None,
    ]
    *
    np.sqrt(
        days_since_last_series[
            None,
            :
        ]
        /
        DRIFT_TIME_UNIT_DAYS
    )
)

# Use the posterior-derived shrunk player volatility for the
# leaderboard forecast. Convert rating-point volatility back to the
# latent scale before applying the OU innovation factor.
forecast_form_scale_samples = (
    performance_volatility_samples
    /
    RATING_SCALE
)

form_innovation_sd_samples = (
    forecast_form_scale_samples
    *
    np.sqrt(
        np.clip(
            1.0
            -
            form_retention_samples ** 2,
            0.0,
            1.0,
        )
    )
)

future_skill_samples = (
    current_skill_samples
    +
    skill_drift_sd_samples
    *
    forecast_rng.standard_normal(
        size=current_skill_samples.shape
    )
)

future_form_samples = (
    expected_form_at_forecast_samples
    +
    form_innovation_sd_samples
    *
    forecast_rng.standard_normal(
        size=expected_form_at_forecast_samples.shape
    )
)

next_performance_predictive_rating_samples = (
    1500.0
    +
    RATING_SCALE
    *
    (
        future_skill_samples
        +
        future_form_samples
        -
        current_population_mean_samples
    )
)

next_performance_sigma = (
    next_performance_predictive_rating_samples.std(
        axis=0,
        ddof=1,
    )
)

next_performance_lower95 = np.quantile(
    next_performance_predictive_rating_samples,
    0.025,
    axis=0,
)

next_performance_upper95 = np.quantile(
    next_performance_predictive_rating_samples,
    0.975,
    axis=0,
)


# ================================================================
# 35. CURRENT RATINGS
# ================================================================

current_rating_samples = (
    1500.0
    +
    RATING_SCALE
    *
    current_centered_skill_samples
)

current_rating_mean = current_rating_samples.mean(
    axis=0
)

current_rating_sigma = current_rating_samples.std(
    axis=0,
    ddof=1,
)

current_rating_lower95 = np.quantile(
    current_rating_samples,
    0.025,
    axis=0,
)

current_rating_upper95 = np.quantile(
    current_rating_samples,
    0.975,
    axis=0,
)

conservative_current_rating = (
    current_rating_mean
    -
    CONSERVATIVE_K
    *
    current_rating_sigma
)

initial_rating_samples = (
    1500.0
    +
    RATING_SCALE
    *
    initial_skill_samples
)

initial_rating_mean = initial_rating_samples.mean(
    axis=0
)

initial_rating_sigma = initial_rating_samples.std(
    axis=0,
    ddof=1,
)

skill_change_from_initial_samples = (
    current_skill_samples
    -
    first_skill_state_samples
)

skill_change_rating_samples = (
    RATING_SCALE
    *
    skill_change_from_initial_samples
)

skill_change_mean = skill_change_rating_samples.mean(
    axis=0
)

skill_change_sigma = skill_change_rating_samples.std(
    axis=0,
    ddof=1,
)

prob_improved_from_initial = (
    skill_change_rating_samples
    >
    0.0
).mean(axis=0)


# ================================================================
# 36. ACTIVITY / NAMES
# ================================================================

player_activity = (
    fit_df
    .group_by("XboxXuid")
    .agg(
        pl.col("_SeriesKey")
        .n_unique()
        .alias("FitSeries"),

        pl.struct(
            [
                "_SeriesKey",
                "EffectiveMatchId",
            ]
        )
        .n_unique()
        .alias("FitGames"),

        pl.col("ParticipationFraction")
        .sum()
        .alias("EquivalentGames"),
    )
)

activity_lookup = {
    xuid:
        (
            int(series),
            int(games),
            float(eq_games),
        )
    for (
        xuid,
        series,
        games,
        eq_games,
    )
    in player_activity.iter_rows()
}

latest_names = (
    fit_df
    .sort("_StartedAtSeconds")
    .group_by("XboxXuid")
    .agg(
        pl.col("GamertagSnapshot")
        .last()
        .alias("GamertagSnapshot")
    )
)

name_lookup = {
    xuid:
        name
    for xuid, name
    in latest_names.iter_rows()
}


# ================================================================
# 37. STYLE POSTERIOR SUMMARY
# ================================================================

style_mean = style_samples.mean(
    axis=0
)

style_sigma = style_samples.std(
    axis=0,
    ddof=1,
)


# ================================================================
# 38. CURRENT PLAYER RATING TABLE
# ================================================================

result = {
    "XboxXuid": [],
    "GamertagSnapshot": [],
    "FitSeries": [],
    "FitGames": [],
    "EquivalentGames": [],
    "InitialRatingMean": [],
    "InitialRatingSigma": [],
    "CurrentRatingMean": [],
    "CurrentRatingSigma": [],
    "CurrentRatingLower95": [],
    "CurrentRatingUpper95": [],
    "ConservativeCurrentRating": [],

    "DaysSinceLastSeries": [],
    "CurrentFormMean": [],
    "CurrentFormSigma": [],
    "FormRetentionToForecast": [],

    "PerformanceVolatility": [],
    "PerformanceVolatilitySigma": [],

    "TypicalOpponentRating": [],
    "TypicalOpponentRatingSigma": [],
    "DifficultyResponsePer100": [],
    "DifficultyResponsePer100Sigma": [],
    "DifficultyResponseLower95": [],
    "DifficultyResponseUpper95": [],
    "PDifficultyResponsePositive": [],

    "ExpectedNextPerformanceRating": [],
    "NextPerformanceSigma": [],
    "NextPerformanceLower95": [],
    "NextPerformanceUpper95": [],

    "SkillChangeFromInitial": [],
    "SkillChangeFromInitialSigma": [],
    "PImprovedFromInitial": [],
}

for style_name in STYLE_NAMES:
    result[
        f"Style_{style_name}_Mean"
    ] = []
    result[
        f"Style_{style_name}_Sigma"
    ] = []


for player_idx in range(
    1,
    NUM_PLAYERS + 1,
):

    player_row = player_idx - 1
    xuid = idx_to_xuid[player_idx]

    fit_series, fit_games, eq_games = (
        activity_lookup[xuid]
    )

    result["XboxXuid"].append(xuid)
    result["GamertagSnapshot"].append(
        name_lookup.get(
            xuid,
            str(xuid),
        )
    )
    result["FitSeries"].append(fit_series)
    result["FitGames"].append(fit_games)
    result["EquivalentGames"].append(eq_games)
    result["InitialRatingMean"].append(
        float(initial_rating_mean[player_row])
    )
    result["InitialRatingSigma"].append(
        float(initial_rating_sigma[player_row])
    )
    result["CurrentRatingMean"].append(
        float(current_rating_mean[player_row])
    )
    result["CurrentRatingSigma"].append(
        float(current_rating_sigma[player_row])
    )
    result["CurrentRatingLower95"].append(
        float(current_rating_lower95[player_row])
    )
    result["CurrentRatingUpper95"].append(
        float(current_rating_upper95[player_row])
    )
    result["ConservativeCurrentRating"].append(
        float(conservative_current_rating[player_row])
    )

    result["DaysSinceLastSeries"].append(
        float(
            days_since_last_series[
                player_row
            ]
        )
    )

    result["CurrentFormMean"].append(
        float(
            current_form_mean[
                player_row
            ]
        )
    )

    result["CurrentFormSigma"].append(
        float(
            current_form_sigma[
                player_row
            ]
        )
    )

    result["FormRetentionToForecast"].append(
        float(
            form_retention_mean[
                player_row
            ]
        )
    )

    result["PerformanceVolatility"].append(
        float(
            performance_volatility_mean[
                player_row
            ]
        )
    )

    result["PerformanceVolatilitySigma"].append(
        float(
            performance_volatility_sigma[
                player_row
            ]
        )
    )

    result["TypicalOpponentRating"].append(
        float(
            typical_opponent_rating_mean[
                player_row
            ]
        )
    )

    result["TypicalOpponentRatingSigma"].append(
        float(
            typical_opponent_rating_sigma[
                player_row
            ]
        )
    )

    result["DifficultyResponsePer100"].append(
        float(
            difficulty_response_per100_mean[
                player_row
            ]
        )
    )

    result["DifficultyResponsePer100Sigma"].append(
        float(
            difficulty_response_per100_sigma[
                player_row
            ]
        )
    )

    result["DifficultyResponseLower95"].append(
        float(
            difficulty_response_per100_lower95[
                player_row
            ]
        )
    )

    result["DifficultyResponseUpper95"].append(
        float(
            difficulty_response_per100_upper95[
                player_row
            ]
        )
    )

    result["PDifficultyResponsePositive"].append(
        float(
            difficulty_response_p_positive[
                player_row
            ]
        )
    )

    result["ExpectedNextPerformanceRating"].append(
        float(
            expected_next_performance_rating[
                player_row
            ]
        )
    )

    result["NextPerformanceSigma"].append(
        float(
            next_performance_sigma[
                player_row
            ]
        )
    )

    result["NextPerformanceLower95"].append(
        float(
            next_performance_lower95[
                player_row
            ]
        )
    )

    result["NextPerformanceUpper95"].append(
        float(
            next_performance_upper95[
                player_row
            ]
        )
    )

    result["SkillChangeFromInitial"].append(
        float(skill_change_mean[player_row])
    )
    result["SkillChangeFromInitialSigma"].append(
        float(skill_change_sigma[player_row])
    )
    result["PImprovedFromInitial"].append(
        (
            0.5
            if fit_series <= 1
            else
            float(
                prob_improved_from_initial[
                    player_row
                ]
            )
        )
    )

    for style_index, style_name in enumerate(
        STYLE_NAMES
    ):
        result[
            f"Style_{style_name}_Mean"
        ].append(
            float(
                style_mean[
                    player_row,
                    style_index,
                ]
            )
        )
        result[
            f"Style_{style_name}_Sigma"
        ].append(
            float(
                style_sigma[
                    player_row,
                    style_index,
                ]
            )
        )


bayesian_current_ratings = (
    pl.DataFrame(result)
    .sort(
        "CurrentRatingMean",
        descending=True,
    )
    .with_columns(
        pl.col("CurrentRatingMean")
        .alias("RatingMean"),

        pl.col("CurrentRatingSigma")
        .alias("RatingSigma"),

        pl.col("ConservativeCurrentRating")
        .alias("ConservativeRating"),
    )
)


# ================================================================
# 39. FULL MEAN LEADERBOARD
# ================================================================

mean_leaderboard = (
    bayesian_current_ratings
    .filter(
        pl.col("FitSeries")
        >=
        MIN_SERIES_FOR_DISPLAY
    )
    .sort(
        "CurrentRatingMean",
        descending=True,
    )
    .select(
        "GamertagSnapshot",
        "CurrentRatingMean",
        "CurrentRatingSigma",
        "CurrentFormMean",
        "ExpectedNextPerformanceRating",
        "PerformanceVolatility",
        "NextPerformanceSigma",
        "TypicalOpponentRating",
        "DifficultyResponsePer100",
        "PDifficultyResponsePositive",
        "ConservativeCurrentRating",
        "SkillChangeFromInitial",
        "PImprovedFromInitial",
        "FitSeries",
        "FitGames",
    )
)

print()
print("FULL CURRENT LEADERBOARD BY POSTERIOR MEAN:")

print_polars_no_wrap(
    mean_leaderboard,
    rows=-1,
)


# ================================================================
# 40. CONSERVATIVE CURRENT LEADERBOARD
# ================================================================

conservative_leaderboard = (
    bayesian_current_ratings
    .filter(
        pl.col("FitSeries")
        >=
        MIN_SERIES_FOR_DISPLAY
    )
    .sort(
        "ConservativeCurrentRating",
        descending=True,
    )
    .select(
        "GamertagSnapshot",
        "ConservativeCurrentRating",
        "CurrentRatingMean",
        "CurrentRatingSigma",
        "CurrentFormMean",
        "ExpectedNextPerformanceRating",
        "PerformanceVolatility",
        "NextPerformanceSigma",
        "TypicalOpponentRating",
        "DifficultyResponsePer100",
        "PDifficultyResponsePositive",
        "SkillChangeFromInitial",
        "FitSeries",
        "FitGames",
    )
    .head(TOP_N)
)

print()
print(
    f"CONSERVATIVE CURRENT LEADERBOARD "
    f"(mean - {CONSERVATIVE_K:g} sigma):"
)

print_polars_no_wrap(
    conservative_leaderboard,
    rows=-1,
)


# ================================================================
# 41. FULL SKILL + FORM HISTORY
# ================================================================

state_records = state_system[
    "state_records"
]

state_record_lookup = {
    int(row["StateIdx"]):
        row
    for row
    in state_records.to_dicts()
}

history_rows = []

for state_idx in range(
    1,
    NUM_SKILL_STATES + 1,
):

    state_row = state_idx - 1
    record = state_record_lookup[state_idx]
    xuid = record["XboxXuid"]

    skill_samples = skill_state_samples[
        :,
        state_row,
    ]

    form_state_samples = form_samples[
        :,
        state_row,
    ]

    performance_samples = (
        skill_samples
        +
        form_state_samples
    )

    current_pop_mean = current_population_mean_samples[
        :,
        0,
    ]

    skill_rating_samples = (
        1500.0
        +
        RATING_SCALE
        *
        (
            skill_samples
            -
            current_pop_mean
        )
    )

    performance_rating_samples = (
        1500.0
        +
        RATING_SCALE
        *
        (
            performance_samples
            -
            current_pop_mean
        )
    )

    form_delta_samples = (
        RATING_SCALE
        *
        form_state_samples
    )

    initial_state_idx = state_system[
        "first_state_by_xuid"
    ][xuid]

    initial_state_samples_for_player = skill_state_samples[
        :,
        initial_state_idx - 1,
    ]

    change_from_initial_samples = (
        RATING_SCALE
        *
        (
            skill_samples
            -
            initial_state_samples_for_player
        )
    )

    previous_state_idx = int(
        record["PreviousStateIdx"]
    )

    if previous_state_idx > 0:

        previous_samples = skill_state_samples[
            :,
            previous_state_idx - 1,
        ]

        change_from_previous_samples = (
            RATING_SCALE
            *
            (
                skill_samples
                -
                previous_samples
            )
        )

        change_previous_mean = float(
            change_from_previous_samples.mean()
        )

        change_previous_sigma = float(
            change_from_previous_samples.std(
                ddof=1
            )
        )

        p_increased_previous = float(
            (
                change_from_previous_samples > 0.0
            ).mean()
        )

    else:

        change_previous_mean = 0.0
        change_previous_sigma = 0.0
        p_increased_previous = 0.5

    history_rows.append(
        {
            "XboxXuid":
                xuid,

            "GamertagSnapshot":
                name_lookup.get(
                    xuid,
                    str(xuid),
                ),

            "StateIdx":
                state_idx,

            "SeriesKey":
                record["SeriesKey"],

            "SeriesStartedAtUnix":
                int(
                    record[
                        "SeriesStartedAtUnix"
                    ]
                ),

            "DeltaDays":
                float(
                    record["DeltaDays"]
                ),

            "SkillRatingMean":
                float(
                    skill_rating_samples.mean()
                ),

            "SkillRatingSigma":
                float(
                    skill_rating_samples.std(
                        ddof=1
                    )
                ),

            "SkillRatingLower95":
                float(
                    np.quantile(
                        skill_rating_samples,
                        0.025,
                    )
                ),

            "SkillRatingUpper95":
                float(
                    np.quantile(
                        skill_rating_samples,
                        0.975,
                    )
                ),

            "LobbyPerformanceRating":
                float(
                    performance_rating_samples.mean()
                ),

            "LobbyPerformanceSigma":
                float(
                    performance_rating_samples.std(
                        ddof=1
                    )
                ),

            "PerformanceDelta":
                float(
                    form_delta_samples.mean()
                ),

            "PerformanceDeltaSigma":
                float(
                    form_delta_samples.std(
                        ddof=1
                    )
                ),

            "PAboveExpected":
                float(
                    (
                        form_delta_samples > 0.0
                    ).mean()
                ),

            "PBelowExpected":
                float(
                    (
                        form_delta_samples < 0.0
                    ).mean()
                ),

            "SkillChangeFromInitial":
                float(
                    change_from_initial_samples.mean()
                ),

            "SkillChangeFromInitialSigma":
                float(
                    change_from_initial_samples.std(
                        ddof=1
                    )
                ),

            "PImprovedFromInitial":
                float(
                    (
                        change_from_initial_samples > 0.0
                    ).mean()
                ),

            "SkillChangeFromPrevious":
                change_previous_mean,

            "SkillChangeFromPreviousSigma":
                change_previous_sigma,

            "PIncreasedFromPrevious":
                p_increased_previous,
        }
    )


dynamic_skill_history = (
    pl.DataFrame(history_rows)
    .with_columns(
        pl.from_epoch(
            pl.col("SeriesStartedAtUnix"),
            time_unit="s",
        )
        .alias("SeriesStartedAt")
    )
    .sort(
        [
            "XboxXuid",
            "SeriesStartedAtUnix",
        ]
    )
)


# ================================================================
# 42. PLAYER FORM SUMMARY
# ================================================================

player_form_summary = (
    dynamic_skill_history
    .group_by(
        [
            "XboxXuid",
            "GamertagSnapshot",
        ]
    )
    .agg(
        pl.len()
        .alias("Series"),

        pl.col("PerformanceDelta")
        .mean()
        .alias("MeanPerformanceDelta"),

        pl.col("PerformanceDelta")
        .median()
        .alias("MedianPerformanceDelta"),

        pl.col("PerformanceDelta")
        .std()
        .alias("SDPerformanceDelta"),

        pl.col("PerformanceDelta")
        .abs()
        .mean()
        .alias("MeanAbsPerformanceDelta"),

        (
            pl.col("PAboveExpected") > 0.95
        )
        .sum()
        .alias("StrongAboveExpectedSeries"),

        (
            pl.col("PBelowExpected") > 0.95
        )
        .sum()
        .alias("StrongBelowExpectedSeries"),

        (
            (
                pl.col("PAboveExpected") > 0.95
            ).sum()
            /
            pl.len()
        )
        .alias("StrongAboveExpectedFraction"),

        (
            (
                pl.col("PBelowExpected") > 0.95
            ).sum()
            /
            pl.len()
        )
        .alias("StrongBelowExpectedFraction"),
    )
    .sort(
        "Series",
        descending=True,
    )
)


player_form_summary = (
    player_form_summary
    .join(
        bayesian_current_ratings
        .select(
            [
                "XboxXuid",
                "GamertagSnapshot",
                "CurrentFormMean",
                "CurrentFormSigma",
                "PerformanceVolatility",
                "PerformanceVolatilitySigma",
                "ExpectedNextPerformanceRating",
                "NextPerformanceSigma",
                "DaysSinceLastSeries",
            ]
        ),
        on=[
            "XboxXuid",
            "GamertagSnapshot",
        ],
        how="left",
    )
)


# ================================================================
# 43. FORM IDENTIFIABILITY AUDIT
# ================================================================

form_identifiability = (
    player_form_summary
    .filter(
        pl.col("Series") >= 10
    )
    .with_columns(
        pl.col("MeanPerformanceDelta")
        .abs()
        .alias("AbsMeanPerformanceDelta")
    )
    .sort(
        "AbsMeanPerformanceDelta",
        descending=True,
    )
)

print()
print("FORM IDENTIFIABILITY AUDIT (>=10 series):")

print_polars_no_wrap(
    form_identifiability,
    rows=-1,
)

if form_identifiability.height > 0:

    print()
    print(
        "Established-player aggregate form statistics:"
    )

    print(
        form_identifiability
        .select(
            [
                pl.len()
                .alias("Players"),

                pl.col("MeanPerformanceDelta")
                .mean()
                .alias("PopulationMeanDelta"),

                pl.col("MeanPerformanceDelta")
                .median()
                .alias("MedianPlayerMeanDelta"),

                pl.col("AbsMeanPerformanceDelta")
                .mean()
                .alias("MeanAbsPlayerMeanDelta"),

                pl.col("AbsMeanPerformanceDelta")
                .median()
                .alias("MedianAbsPlayerMeanDelta"),
            ]
        )
    )


# ================================================================
# 44. MODE-SPECIFIC CURRENT RATINGS
# ================================================================

mode_fit_samples = np.einsum(
    "spk,smk->spm",
    style_samples,
    mode_pref_samples,
)

mode_rating_samples = (
    1500.0
    +
    RATING_SCALE
    *
    (
        current_skill_samples[
            :,
            :,
            None,
        ]
        -
        current_population_mean_samples[
            :,
            :,
            None,
        ]
        +
        mode_fit_samples
    )
)

mode_specialisation_samples = (
    RATING_SCALE
    *
    mode_fit_samples
)

mode_rating_mean = mode_rating_samples.mean(
    axis=0
)

mode_rating_sigma = mode_rating_samples.std(
    axis=0,
    ddof=1,
)

mode_rating_lower95 = np.quantile(
    mode_rating_samples,
    0.025,
    axis=0,
)

mode_rating_upper95 = np.quantile(
    mode_rating_samples,
    0.975,
    axis=0,
)

mode_specialisation_mean = mode_specialisation_samples.mean(
    axis=0
)

mode_conservative = (
    mode_rating_mean
    -
    CONSERVATIVE_K
    *
    mode_rating_sigma
)

idx_to_mode = {
    idx:
        mode
    for mode, idx
    in mode_to_idx.items()
}

mode_rows = []

for player_idx in range(
    1,
    NUM_PLAYERS + 1,
):

    player_row = player_idx - 1
    xuid = idx_to_xuid[player_idx]

    for mode_idx in range(
        1,
        NUM_MODES + 1,
    ):

        mode_row = mode_idx - 1

        mode_rows.append(
            {
                "XboxXuid": xuid,
                "GamertagSnapshot": name_lookup.get(
                    xuid,
                    str(xuid),
                ),
                "Mode": idx_to_mode[mode_idx],
                "CurrentRatingMean": float(
                    current_rating_mean[player_row]
                ),
                "ModeRatingMean": float(
                    mode_rating_mean[
                        player_row,
                        mode_row,
                    ]
                ),
                "ModeRatingSigma": float(
                    mode_rating_sigma[
                        player_row,
                        mode_row,
                    ]
                ),
                "ModeRatingLower95": float(
                    mode_rating_lower95[
                        player_row,
                        mode_row,
                    ]
                ),
                "ModeRatingUpper95": float(
                    mode_rating_upper95[
                        player_row,
                        mode_row,
                    ]
                ),
                "ModeConservativeRating": float(
                    mode_conservative[
                        player_row,
                        mode_row,
                    ]
                ),
                "ModeSpecialisation": float(
                    mode_specialisation_mean[
                        player_row,
                        mode_row,
                    ]
                ),
                "FitSeries": int(
                    activity_lookup[xuid][0]
                ),
            }
        )

mode_ratings = pl.DataFrame(
    mode_rows
)


# ================================================================
# 45. SLAYER LEADERBOARDS
# ================================================================

slayer_rows = (
    mode_ratings
    .filter(
        pl.col("Mode")
        .str.to_lowercase()
        ==
        SLAYER_MODE_NAME.lower()
    )
)

if slayer_rows.height > 0:

    slayer_leaderboard = (
        slayer_rows
        .sort(
            "ModeRatingMean",
            descending=True,
        )
    )

    print()
    print(
        "SLAYER LEADERBOARD BY CURRENT MODE RATING:"
    )

    print_polars_no_wrap(
        slayer_leaderboard
        .select(
            [
                "GamertagSnapshot",
                "ModeRatingMean",
                "ModeRatingSigma",
                "ModeConservativeRating",
                "CurrentRatingMean",
                "ModeSpecialisation",
                "FitSeries",
            ]
        ),
        rows=-1,
    )

    slayer_specialists = (
        slayer_rows
        .sort(
            "ModeSpecialisation",
            descending=True,
        )
    )

    print()
    print("SLAYER SPECIALISTS:")

    print_polars_no_wrap(
        slayer_specialists
        .select(
            [
                "GamertagSnapshot",
                "CurrentRatingMean",
                "ModeRatingMean",
                "ModeSpecialisation",
                "ModeRatingSigma",
                "FitSeries",
            ]
        ),
        rows=-1,
    )

else:

    print()
    print(
        f"No mode named {SLAYER_MODE_NAME!r} "
        f"was found in the fitted mode vocabulary."
    )


# ================================================================
# 46. DIFFICULTY-RESPONSE LEADERBOARDS / CURVES
# ================================================================

difficulty_response_all = (
    bayesian_current_ratings
    .select(
        [
            "XboxXuid",
            "GamertagSnapshot",
            "CurrentRatingMean",
            "TypicalOpponentRating",
            "TypicalOpponentRatingSigma",
            "DifficultyResponsePer100",
            "DifficultyResponsePer100Sigma",
            "DifficultyResponseLower95",
            "DifficultyResponseUpper95",
            "PDifficultyResponsePositive",
            "FitSeries",
            "FitGames",
        ]
    )
)

difficulty_response_table = (
    difficulty_response_all
    .filter(
        pl.col("FitSeries")
        >=
        DIFFICULTY_DISPLAY_MIN_SERIES
    )
)

strong_lobby_responders = (
    difficulty_response_table
    .sort(
        "DifficultyResponsePer100",
        descending=True,
    )
)

easy_lobby_responders = (
    difficulty_response_table
    .sort(
        "DifficultyResponsePer100",
        descending=False,
    )
)

print()
print(
    "STRONG-LOBBY RESPONSE "
    f"(>= {DIFFICULTY_DISPLAY_MIN_SERIES} fit series):"
)
print_polars_no_wrap(
    strong_lobby_responders
)

print()
print(
    "NEGATIVE DIFFICULTY RESPONSE "
    f"(>= {DIFFICULTY_DISPLAY_MIN_SERIES} fit series):"
)
print_polars_no_wrap(
    easy_lobby_responders
)


difficulty_curve_rows = []

for player_idx in range(
    1,
    NUM_PLAYERS + 1,
):

    player_row = player_idx - 1
    xuid = idx_to_xuid[player_idx]

    for opponent_rating in (
        DIFFICULTY_CURVE_OPPONENT_RATINGS
    ):

        curve_samples = (
            expected_next_performance_rating_samples[
                :,
                player_row,
            ]
            +
            difficulty_response_samples[
                :,
                player_row,
            ]
            *
            (
                float(opponent_rating)
                -
                typical_opponent_rating_samples[
                    :,
                    player_row,
                ]
            )
        )

        difficulty_curve_rows.append(
            {
                "XboxXuid":
                    xuid,

                "GamertagSnapshot":
                    name_lookup.get(
                        xuid,
                        str(xuid),
                    ),

                "OpponentRating":
                    float(opponent_rating),

                "ExpectedPerformanceMean":
                    float(curve_samples.mean()),

                "ExpectedPerformanceSigma":
                    float(
                        curve_samples.std(
                            ddof=1
                        )
                    ),

                "ExpectedPerformanceLower95":
                    float(
                        np.quantile(
                            curve_samples,
                            0.025,
                        )
                    ),

                "ExpectedPerformanceUpper95":
                    float(
                        np.quantile(
                            curve_samples,
                            0.975,
                        )
                    ),
            }
        )


difficulty_response_curves = (
    pl.DataFrame(
        difficulty_curve_rows
    )
    .sort(
        [
            "XboxXuid",
            "OpponentRating",
        ]
    )
)


# ================================================================
# 47. POSTERIOR PLAYER TELEMETRY PROFILES
# ================================================================
#
# Profiles are evaluated at each player's personal typical opponent
# strength, so the centred difficulty-response term is zero.
#
# Current persistent skill + decayed current form are retained.
# ObjectiveFraction is kept separate in the likelihood but displayed
# alongside the six general telemetry predictions here.
#
# PressureIndex is derived after prediction and is not a likelihood
# target, avoiding double-counting DPM and damage-taken-per-life.
# ================================================================

telemetry_profile_rows = []

objective_active_mode_np = (
    fit_data[
        "objective_active_mode_mask"
    ]
    .detach()
    .cpu()
    .numpy()
)

ability_basis_np = (
    ABILITY_BASIS
    .detach()
    .cpu()
    .numpy()
)

ability_coefficients_samples = (
    beta_samples
    @
    ability_basis_np
)

profile_relative_performance_samples = (
    current_skill_samples
    +
    expected_form_at_forecast_samples
    -
    player_mean_difficulty_samples
)

for player_idx in range(
    1,
    NUM_PLAYERS + 1,
):

    player_row = player_idx - 1
    xuid = idx_to_xuid[player_idx]

    for mode_idx in range(
        1,
        NUM_MODES + 1,
    ):

        mode_row = mode_idx - 1
        mode_name = idx_to_mode[
            mode_idx
        ]

        telemetry_mu_std_samples = (
            telemetry_intercept_samples
            +
            mode_telemetry_samples[
                :,
                mode_row,
                :,
            ]
            +
            style_samples[
                :,
                player_row,
                :GENERAL_TELEMETRY_DIM,
            ]
            +
            profile_relative_performance_samples[
                :,
                player_row,
                None,
            ]
            *
            ability_coefficients_samples
        )

        telemetry_mu_original_samples = (
            telemetry_mu_std_samples
            *
            telemetry_std[
                None,
                :,
            ]
            +
            telemetry_mean[
                None,
                :,
            ]
        )

        objective_prediction_samples = (
            objective_intercept_samples
            +
            mode_objective_samples[
                :,
                mode_row,
            ]
            +
            style_samples[
                :,
                player_row,
                OBJECTIVE_STYLE_INDEX,
            ]
        )

        objective_prediction_original_samples = (
            objective_prediction_samples
            *
            objective_std
            +
            objective_mean
        )

        objective_prediction_original_samples = np.clip(
            objective_prediction_original_samples,
            0.0,
            1.0,
        )

        mode_mean_dpm, mode_mean_dtpl = (
            mode_pressure_lookup.get(
                mode_name,
                (
                    np.nan,
                    np.nan,
                ),
            )
        )

        predicted_dpm = np.maximum(
            telemetry_mu_original_samples[
                :,
                DAMAGE_PER_MINUTE_INDEX,
            ],
            0.0,
        )

        predicted_dtpl = np.maximum(
            telemetry_mu_original_samples[
                :,
                DAMAGE_TAKEN_PER_LIFE_INDEX,
            ],
            0.0,
        )

        if (
            np.isfinite(mode_mean_dpm)
            and
            np.isfinite(mode_mean_dtpl)
            and
            mode_mean_dpm > PRESSURE_INDEX_EPS
            and
            mode_mean_dtpl > PRESSURE_INDEX_EPS
        ):

            pressure_samples = (
                predicted_dpm
                /
                mode_mean_dpm
                *
                predicted_dtpl
                /
                mode_mean_dtpl
            )

            pressure_mean = float(
                pressure_samples.mean()
            )

            pressure_sigma = float(
                pressure_samples.std(
                    ddof=1
                )
            )

        else:

            pressure_mean = None
            pressure_sigma = None

        row = {
            "XboxXuid":
                xuid,

            "GamertagSnapshot":
                name_lookup.get(
                    xuid,
                    str(xuid),
                ),

            "Mode":
                mode_name,

            "CurrentRatingMean":
                float(
                    current_rating_mean[
                        player_row
                    ]
                ),

            "ExpectedNextPerformanceRating":
                float(
                    expected_next_performance_rating[
                        player_row
                    ]
                ),

            "TypicalOpponentRating":
                float(
                    typical_opponent_rating_mean[
                        player_row
                    ]
                ),

            "DifficultyResponsePer100":
                float(
                    difficulty_response_per100_mean[
                        player_row
                    ]
                ),

            "PressureIndexMean":
                pressure_mean,

            "PressureIndexSigma":
                pressure_sigma,

            "FitSeries":
                int(
                    activity_lookup[
                        xuid
                    ][0]
                ),
        }

        for telemetry_index, telemetry_name in enumerate(
            GENERAL_TELEMETRY_COLS
        ):

            values = telemetry_mu_original_samples[
                :,
                telemetry_index,
            ]

            row[
                f"Pred_{telemetry_name}_Mean"
            ] = float(values.mean())

            row[
                f"Pred_{telemetry_name}_Sigma"
            ] = float(
                values.std(
                    ddof=1
                )
            )

        if bool(
            objective_active_mode_np[
                mode_row
            ]
        ):

            row[
                "Pred_ObjectiveFraction_Mean"
            ] = float(
                objective_prediction_original_samples.mean()
            )

            row[
                "Pred_ObjectiveFraction_Sigma"
            ] = float(
                objective_prediction_original_samples.std(
                    ddof=1
                )
            )

        else:

            row[
                "Pred_ObjectiveFraction_Mean"
            ] = None

            row[
                "Pred_ObjectiveFraction_Sigma"
            ] = None

        telemetry_profile_rows.append(
            row
        )


player_telemetry_profiles = (
    pl.DataFrame(
        telemetry_profile_rows
    )
    .sort(
        [
            "Mode",
            "ExpectedNextPerformanceRating",
        ],
        descending=[
            False,
            True,
        ],
    )
)


# ================================================================
# 46. POSTERIOR HYPERPARAMETER SUMMARIES
# ================================================================

def scalar_sample_summary(values):

    array = np.asarray(
        [
            float(v)
            for v in values
        ]
    )

    return (
        float(array.mean()),
        float(array.std(ddof=1)),
        float(np.quantile(array, 0.025)),
        float(np.quantile(array, 0.975)),
    )


print()
print("Posterior population scales:")

scale_outputs = [
    (
        "tau_initial_skill",
        tau_initial_skill_samples,
    ),
    (
        "tau_skill_drift",
        tau_skill_drift_samples,
    ),
    (
        "tau_style",
        tau_style_samples,
    ),
    (
        "tau_chemistry",
        tau_chemistry_samples,
    ),
]

if USE_DIFFICULTY_RESPONSE:
    scale_outputs.append(
        (
            "tau_difficulty_response",
            tau_difficulty_response_samples,
        )
    )

if USE_PLAYER_SERIES_FORM:
    scale_outputs.append(
        (
            "tau_form",
            tau_form_samples,
        )
    )

if USE_SERIES_EFFECT:
    scale_outputs.append(
        (
            "tau_series",
            tau_series_samples,
        )
    )

for name, values in scale_outputs:

    mean, sd, lo, hi = scalar_sample_summary(
        values
    )

    print(
        f"{name:24s}: "
        f"{mean:.5f} +/- {sd:.5f} "
        f"[95% {lo:.5f}, {hi:.5f}]"
    )

if USE_DIFFICULTY_RESPONSE:

    tau_diff_np = (
        torch.stack(
            tau_difficulty_response_samples,
            dim=0,
        )
        .numpy()
        .reshape(-1)
    )

    print()
    print(
        "Population difficulty-response scale "
        "(rating points per +100 opponent rating):"
    )
    print(
        f"  mean = {100.0 * tau_diff_np.mean():.3f}"
    )
    print(
        f"  95%  = "
        f"[{100.0 * np.quantile(tau_diff_np, 0.025):.3f}, "
        f"{100.0 * np.quantile(tau_diff_np, 0.975):.3f}]"
    )

if USE_PLAYER_SERIES_FORM:

    decay_mean, decay_sd, decay_lo, decay_hi = (
        scalar_sample_summary(
            form_decay_days_samples
        )
    )

    half_life_samples = [
        float(v)
        *
        math.log(2.0)
        for v
        in form_decay_days_samples
    ]

    half_mean, half_sd, half_lo, half_hi = (
        scalar_sample_summary(
            half_life_samples
        )
    )

    print(
        f"{'form_decay_days':24s}: "
        f"{decay_mean:.3f} +/- {decay_sd:.3f} "
        f"[95% {decay_lo:.3f}, {decay_hi:.3f}]"
    )

    print(
        f"{'form_half_life_days':24s}: "
        f"{half_mean:.3f} +/- {half_sd:.3f} "
        f"[95% {half_lo:.3f}, {half_hi:.3f}]"
    )

    print()
    print(
        "Player PerformanceVolatility summary "
        "(posterior historical form SD, shrunk toward population):"
    )

    volatility_summary = pl.DataFrame(
        {
            "GamertagSnapshot":
                [
                    name_lookup[
                        idx_to_xuid[
                            player_idx
                        ]
                    ]
                    for player_idx
                    in range(
                        1,
                        NUM_PLAYERS + 1,
                    )
                ],

            "PerformanceVolatility":
                performance_volatility_mean,

            "PerformanceVolatilitySigma":
                performance_volatility_sigma,

            "FitSeries":
                [
                    activity_lookup[
                        idx_to_xuid[
                            player_idx
                        ]
                    ][0]
                    for player_idx
                    in range(
                        1,
                        NUM_PLAYERS + 1,
                    )
                ],
        }
    ).sort(
        "PerformanceVolatility",
        descending=True,
    )

    print_polars_no_wrap(
        volatility_summary.head(
            TOP_N
        ),
        rows=-1,
    )


# ================================================================
# 47. PERFORMANCE -> TELEMETRY COEFFICIENTS
# ================================================================

beta_mean = beta_samples.mean(
    axis=0
)

beta_sigma = beta_samples.std(
    axis=0,
    ddof=1,
)

beta_lower = np.quantile(
    beta_samples,
    0.025,
    axis=0,
)

beta_upper = np.quantile(
    beta_samples,
    0.975,
    axis=0,
)

print()
print(
    "Dynamic performance -> telemetry coefficients:"
)

for (
    name,
    mean,
    sigma,
    lower,
    upper,
) in zip(
    ABILITY_NAMES,
    beta_mean,
    beta_sigma,
    beta_lower,
    beta_upper,
):
    print(
        f"{name:28s}: "
        f"{mean:.4f} +/- {sigma:.4f} "
        f"[95% {lower:.4f}, {upper:.4f}]"
    )


# ================================================================
# 48. SAVE OUTPUTS
# ================================================================

OUTPUT_SUFFIX = (
    "final"
    if FINAL_FIT
    else
    "development"
)

current_ratings_path = Path(
    f"bayesian_dynamic_ou_current_ratings_{OUTPUT_SUFFIX}.parquet"
)
history_path = Path(
    f"bayesian_dynamic_ou_skill_history_{OUTPUT_SUFFIX}.parquet"
)
mode_ratings_path = Path(
    f"bayesian_dynamic_ou_mode_ratings_{OUTPUT_SUFFIX}.parquet"
)
form_summary_path = Path(
    f"bayesian_dynamic_ou_form_summary_{OUTPUT_SUFFIX}.parquet"
)
difficulty_response_path = Path(
    f"bayesian_dynamic_ou_difficulty_response_{OUTPUT_SUFFIX}.parquet"
)
difficulty_curves_path = Path(
    f"bayesian_dynamic_ou_difficulty_curves_{OUTPUT_SUFFIX}.parquet"
)
telemetry_profiles_path = Path(
    f"bayesian_dynamic_ou_telemetry_profiles_{OUTPUT_SUFFIX}.parquet"
)
training_history_path = Path(
    f"bayesian_dynamic_ou_training_history_{OUTPUT_SUFFIX}.parquet"
)
normalisation_path = Path(
    f"bayesian_dynamic_ou_normalisation_{OUTPUT_SUFFIX}.npz"
)
posterior_path = Path(
    f"bayesian_dynamic_ou_variational_posterior_{OUTPUT_SUFFIX}.pt"
)

bayesian_current_ratings.write_parquet(
    current_ratings_path
)

dynamic_skill_history.write_parquet(
    history_path
)

mode_ratings.write_parquet(
    mode_ratings_path
)

player_form_summary.write_parquet(
    form_summary_path
)

difficulty_response_all.write_parquet(
    difficulty_response_path
)

difficulty_response_curves.write_parquet(
    difficulty_curves_path
)

player_telemetry_profiles.write_parquet(
    telemetry_profiles_path
)

pl.DataFrame(
    {
        "step":
            np.arange(
                1,
                len(loss_history) + 1,
            ),

        "negative_elbo":
            loss_history,

        "negative_elbo_per_observation":
            np.asarray(loss_history)
            /
            num_display_observations,
    }
).write_parquet(
    training_history_path
)

np.savez(
    normalisation_path,
    telemetry_mean=telemetry_mean,
    telemetry_std=telemetry_std,
    objective_mean=objective_mean,
    objective_std=objective_std,
    rating_scale=RATING_SCALE,
    drift_time_unit_days=DRIFT_TIME_UNIT_DAYS,
    performance_forecast_extra_days=
        PERFORMANCE_FORECAST_EXTRA_DAYS,
    form_decay_prior_median_days=
        FORM_DECAY_MEDIAN_DAYS,
    form_volatility_prior_series=
        FORM_VOLATILITY_PRIOR_SERIES,

    difficulty_response_prior_scale=
        DIFFICULTY_RESPONSE_PRIOR_SCALE,
)

torch.save(
    pyro.get_param_store().get_state(),
    posterior_path,
)

print()
print("Saved:")
print(f"  {current_ratings_path}")
print(f"  {history_path}")
print(f"  {mode_ratings_path}")
print(f"  {form_summary_path}")
print(f"  {difficulty_response_path}")
print(f"  {difficulty_curves_path}")
print(f"  {telemetry_profiles_path}")
print(f"  {training_history_path}")
print(f"  {normalisation_path}")
print(f"  {posterior_path}")

print()
print("Interpretation:")
print(
    "  CurrentRatingMean         = latest persistent dynamic skill"
)
print(
    "  SkillChangeFromInitial    = persistent change over history"
)
print(
    "  LobbyPerformanceRating    = dynamic skill + mean-reverting form"
)
print(
    "  PerformanceDelta          = historical mean-reverting form state"
)
print(
    "  ModeRatingMean            = current skill + mode/style fit"
)
print(
    "  CurrentFormMean           = expected retained hot/cold form now"
)
print(
    "  PerformanceVolatility     = posterior historical form SD with population shrinkage"
)
print(
    "  ExpectedNextPerformanceRating = skill + expected retained form"
)
print(
    "  NextPerformanceSigma      = posterior-predictive next-series SD"
)
print(
    "  DifficultyResponsePer100  = response to +100 opponent rating"
)
print(
    "  PressureIndexMean         = derived mode-normalised pressure/exposure"
)
print()
print(
    "For a production leaderboard after model selection, "
    "set FINAL_FIT = True and rerun so all available series "
    "contribute to the dynamic skill history."
)
