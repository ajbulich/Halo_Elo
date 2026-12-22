import sqlite3
import polars as pl


db_path = "leaderboard-1238795949266964560/leaderboard-1238795949266964560.sqlite"

df = pl.read_database_uri(
    query="""
        SELECT
            p.MatchId,
            p.XboxXuid,
            p.GamertagSnapshot,
            p.TeamId,
            p.GameWon,
            p.Kills,
            p.Deaths,
            p.Assists,
            p.DamageDealt,
            p.DamageTaken,
            p.DamageRatio,
            p.AvgLifeSeconds,
            p.AvgDamagePerLife,
            p.PersonalScore,
            p.ObjectiveTimeSeconds,
            p.ObjectiveTeamContribution,
            g.ModeName,
            p.ObjectiveStatsJson,
            g.MapName,
            g.StartedAt
        FROM LeaderboardGamePlayers AS p
        JOIN LeaderboardGames AS g
            ON p.MatchId = g.MatchId
    """,
    uri=f"sqlite://{db_path}",
)

print(df)
ctf = df.filter(
    pl.col("ModeName").is_in(["Capture the Flag", "CTF"])
)

print(
    ctf.select(
        "GamertagSnapshot",
        "ModeName",
        "ObjectiveStatsJson",
    ).head()
)


player_summary = (
    df.group_by(["XboxXuid", "GamertagSnapshot"])
    .agg(
        pl.len().alias("GamesPlayed"),
        pl.col("Kills").sum().alias("Kills"),
        pl.col("Deaths").sum().alias("Deaths"),
        pl.col("Assists").sum().alias("Assists"),
        pl.col("DamageDealt").sum().alias("DamageDealt"),
        pl.col("DamageTaken").sum().alias("DamageTaken"),
        pl.col("DamageRatio").mean().alias("AvgDamageRatio"),
    )
    .with_columns(
        (pl.col("Kills") / pl.col("Deaths")).alias("KD")
    )
    .sort("GamesPlayed", descending=True)
)

print(player_summary)

player_games = (
    df.filter(pl.col("GamertagSnapshot") == "q apoIlo p")
      .sort("StartedAt")
)

print(player_games["AvgDamagePerLife"])

print(df.columns)

import polars as pl

# Columns we don't really need to assess for missingness
# You can remove this exclusion if you want MatchId included too.
check_cols = [c for c in df.columns if c != "MatchId"]


def missing_expr(col: str) -> pl.Expr:
    """
    True where a value should be considered missing.

    Handles:
      - null
      - NaN for floating-point columns
      - empty strings / common textual missing markers for strings
    """
    dtype = df.schema[col]

    expr = pl.col(col).is_null()

    # NaN only makes sense for floating point columns
    if dtype in (pl.Float32, pl.Float64):
        expr = expr | pl.col(col).is_nan()

    # Optional: also regard these string values as missing
    if dtype == pl.String:
        expr = (
            expr
            | (pl.col(col).str.strip_chars() == "")
            | pl.col(col).str.to_lowercase().is_in(
                ["nan", "null", "none", "na", "n/a"]
            )
        )

    return expr


# ---------------------------------------------------------
# 1. For every match, determine whether each column has
#    AT LEAST ONE missing value among its players
# ---------------------------------------------------------

match_missing = (
    df.group_by("MatchId")
    .agg(
        [
            missing_expr(col).any().alias(col)
            for col in check_cols
        ]
    )
)


# ---------------------------------------------------------
# 2. Calculate percentage of matches affected
# ---------------------------------------------------------

n_matches = match_missing.height

missing_summary = pl.DataFrame({
    "Column": check_cols,
    "MatchesMissing": [
        match_missing[col].sum()
        for col in check_cols
    ],
}).with_columns(
    (
        pl.col("MatchesMissing") / n_matches * 100
    ).alias("MissingMatchPercent")
).sort(
    "MissingMatchPercent",
    descending=True
)

print(f"Unique matches checked: {n_matches:,}")
print(missing_summary)

ctf = (
    df.filter(
        pl.col("ModeName").is_in(["Capture the Flag", "CTF"])
    )
    .with_columns(
        pl.col("ObjectiveStatsJson")
        .str.json_path_match("$.CaptureTheFlagStats.FlagGrabs")
        .cast(pl.Int64)
        .alias("FlagGrabs"),

        pl.col("ObjectiveStatsJson")
        .str.json_path_match("$.CaptureTheFlagStats.FlagReturns")
        .cast(pl.Int64)
        .alias("FlagReturns"),

        pl.col("ObjectiveStatsJson")
        .str.json_path_match("$.CaptureTheFlagStats.FlagCaptures")
        .cast(pl.Int64)
        .alias("FlagCaptures"),

        pl.col("ObjectiveStatsJson")
        .str.json_path_match("$.CaptureTheFlagStats.FlagSteals")
        .cast(pl.Int64)
        .alias("FlagSteals"),

        pl.col("ObjectiveStatsJson")
        .str.json_path_match("$.CaptureTheFlagStats.FlagCaptureAssists")
        .cast(pl.Int64)
        .alias("FlagCaptureAssists"),

        pl.col("ObjectiveStatsJson")
        .str.json_path_match("$.CaptureTheFlagStats.FlagCarriersKilled")
        .cast(pl.Int64)
        .alias("FlagCarriersKilled"),
    )
)

print(
    ctf.select(
        "GamertagSnapshot",
        "Kills",
        "Deaths",
        "FlagGrabs",
        "FlagReturns",
        "FlagCaptures",
        "FlagSteals",
        "FlagCaptureAssists",
        "FlagCarriersKilled",
    ).head(20)
)

ctf_players = (
    ctf.group_by(["XboxXuid", "GamertagSnapshot"])
    .agg(
        pl.len().alias("CTFGames"),
        pl.col("FlagGrabs").sum().alias("FlagGrabs"),
        pl.col("FlagReturns").sum().alias("FlagReturns"),
        pl.col("FlagCaptures").sum().alias("FlagCaptures"),
        pl.col("FlagSteals").sum().alias("FlagSteals"),
        pl.col("FlagCaptureAssists").sum().alias("FlagCaptureAssists"),
        pl.col("FlagCarriersKilled").sum().alias("FlagCarriersKilled"),
    )
    .sort("FlagGrabs", descending=True)
)

print(ctf_players)

player = ctf_players.filter(
    pl.col("GamertagSnapshot") == "MIJEiam"
)

print(player)