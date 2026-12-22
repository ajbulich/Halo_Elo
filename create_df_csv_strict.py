"""Build strict 4v4 Halo player data for halo_bayesian_v4_3_stable.ipynb.
Requires Python 3.10+ and recent Polars. Run from the project root:
    python create_df_csv_strict.py --guild-id 1238795949266964560
    python create_df_csv_strict.py samples --output trial.parquet

Omit --guild-id for all guilds. Writes <output_stem>_rejected.csv alongside
the parquet. Use a complete paired export for training. Every retained fragment
must have four distinct XUIDs per side. Substitutions between fragments are
allowed. Reused physical match IDs disqualify all affected games in this run.
The notebook still handles account aliases and its own excluded series.
"""
import argparse
import os
import tempfile
from pathlib import Path

import polars as pl

KEY = ["GuildId", "QueueNumber", "MatchId"]
PLAYER_FIELDS = """MatchId GuildId QueueNumber QueueChannelId XboxXuid
DiscordUserId GamertagSnapshot TeamId PresentAtBeginning GameWon
RankInMatch PersonalScore Kills Deaths Assists
HeadshotKills Kda Accuracy ShotsHit ShotsFired
DamageDealt DamageTaken DamageRatio AvgLifeSeconds AvgDamagePerLife
MedalCount MedalPoints MythicMedalCount MedalsJson ObjectiveTimeSeconds
ObjectiveTeamContribution ObjectiveStatsJson""".split()
GAME_FIELDS = KEY + """GameIndexInSeries GameVariantCategory ModeName MapName MapAssetId
MapVersionId Team0Score Team1Score StartedAt EndedAt""".split()
TEXT_FIELDS = set("""
MatchId GuildId QueueChannelId XboxXuid DiscordUserId GamertagSnapshot
MedalsJson ObjectiveStatsJson ModeName MapName MapAssetId MapVersionId
""".split())
FLOAT_FIELDS = set("""
Kda Accuracy DamageRatio AvgLifeSeconds AvgDamagePerLife
ObjectiveTimeSeconds ObjectiveTeamContribution
""".split())


def read_export(path, fields, guild_id):
    # Keep identifiers exact even with blank Discord IDs and very large guild IDs.
    types = {k: pl.String if k in TEXT_FIELDS else
             pl.Float64 if k in FLOAT_FIELDS else pl.Int64 for k in fields}
    frame = pl.scan_csv(path, schema_overrides=types, infer_schema=False)
    missing = set(fields) - set(frame.collect_schema().names())
    if missing:
        raise ValueError(f"{path} is missing {sorted(missing)}")
    if guild_id is not None:
        frame = frame.filter(pl.col("GuildId") == guild_id)
    data = frame.select(fields).collect()
    if data.is_empty():
        raise ValueError(f"No matching rows in {path} for guild {guild_id!r}")
    if any(data.select(KEY).null_count().row(0)):
        raise ValueError(f"Missing join key in {path}")
    return data


def load_players(directory, guild_id):
    players = read_export(directory / "LeaderboardGamePlayers.csv", PLAYER_FIELDS, guild_id)
    games = read_export(directory / "LeaderboardGames.csv", GAME_FIELDS, guild_id)

    joined = players.join(games, on=KEY, how="inner", validate="m:1")
    if joined.height != players.height:
        raise ValueError(f"{players.height - joined.height} player rows lack matching games. "
                         "Check that the two files come from the same export.")
    print("Input player rows by guild:")
    print(joined.group_by("GuildId").len().sort("len", descending=True))
    # Not exported. The original pipeline recomputes this after merging restarts.
    return joined.with_columns(pl.lit(None, dtype=pl.Float64).alias("ObjectiveGameContribution"))


# ---------------------------------------------------------------------
# Helpers for the JSON objective fields
# ---------------------------------------------------------------------

OBJ = pl.col("ObjectiveStatsJson")


def json_int(path: str, alias: str) -> pl.Expr:
    """Extract an integer from ObjectiveStatsJson."""
    return (
        OBJ
        .str.json_path_match(path)
        .cast(pl.Int64, strict=False)
        .alias(alias)
    )


def json_float(path: str, alias: str) -> pl.Expr:
    """Extract a float from ObjectiveStatsJson."""
    return (
        OBJ
        .str.json_path_match(path)
        .cast(pl.Float64, strict=False)
        .alias(alias)
    )


def json_duration_seconds(path: str, alias: str) -> pl.Expr:
    """
    Convert Halo ISO-8601 duration strings such as:

        PT0S
        PT9.4S
        PT1M3.2S
        PT2M26.6S

    into seconds.

    If the JSON path does not exist, leave it as null.
    """
    s = OBJ.str.json_path_match(path)

    hours = (
        s.str.extract(r"(\d+(?:\.\d+)?)H", 1)
        .cast(pl.Float64, strict=False)
        .fill_null(0.0)
    )

    minutes = (
        s.str.extract(r"(\d+(?:\.\d+)?)M", 1)
        .cast(pl.Float64, strict=False)
        .fill_null(0.0)
    )

    seconds = (
        s.str.extract(r"(\d+(?:\.\d+)?)S", 1)
        .cast(pl.Float64, strict=False)
        .fill_null(0.0)
    )

    total_seconds = hours * 3600 + minutes * 60 + seconds

    return (
        pl.when(s.is_not_null())
        .then(total_seconds)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias(alias)
    )


GAME = ["GuildId", "QueueNumber", "EffectiveMatchId"]
TOLERANCE = 0.01


def strict_filter(raw, games, unknown_xuids):
    """Check retained raw fragments and effective games. Reject whole games only."""
    c = pl.col
    name = c("GamertagSnapshot").fill_null("").str.to_lowercase().str.replace_all(
        r"[^\p{L}\p{N}]+", ""
    )
    xuid = c("XboxXuid").fill_null("")
    final = c("MatchId") == c("EffectiveMatchId")
    win = c("GameWon")
    # A single raw game may have been registered in multiple queues or guilds.
    # Reject every affected effective game, including overlapping restart chains.
    repeated = (
        raw.select(GAME + ["MatchId"]).unique()
        .group_by("MatchId").len().filter(c("len") > 1)
        .select("MatchId").with_columns(pl.lit(True).alias("_reused"))
    )
    fragments = (
        raw.join(repeated, on="MatchId", how="left")
        .group_by(GAME + ["MatchId"])
        .agg(
            c("_reused").fill_null(False).any().alias("reused_match_id"),
            (name.is_in(["", "unknown"]) | xuid.is_in(unknown_xuids)
             | ~xuid.str.contains(r"^[0-9]*[1-9][0-9]*$")).any().alias("unknown_identity"),
            (xuid.n_unique() != pl.len()).alias("duplicate_player"),
            (~c("TeamId").is_in([0, 1]).fill_null(False)).any().alias("invalid_team"),
            pl.any_horizontal([
                xuid.filter(c("TeamId") == t).n_unique() != 4 for t in (0, 1)
            ]).alias("fragment_not_4v4"),
            ((c("_FragmentDurationSeconds") <= 0).fill_null(True)
             | c("_FragmentGameIndex").is_null()).any().alias("invalid_fragment"),
            # Only the final fragment decides the outcome. Do not infer the winner
            # from score totals, which may not represent rounds won.
            (final.first() & (
                (~win.is_in([0, 1]).fill_null(False)).any()
                | (win.n_unique() != 2)
                | pl.any_horizontal([
                    win.filter(c("TeamId") == t).n_unique() != 1 for t in (0, 1)
                ])
            )).alias("invalid_result"),
        )
    )
    flags = fragments.columns[len(GAME) + 1:]
    fragment_audit = fragments.group_by(GAME).agg(
        *[c(k).any() for k in flags],
        c("MatchId").filter(c("reused_match_id")).sort().str.join("|").alias("RepeatedMatchIds"),
        c("MatchId").filter(pl.any_horizontal(flags)).sort().str.join("|").alias("FlaggedMatchIds"),
    )
    fraction = c("ParticipationFraction")
    summary = games.group_by(GAME).agg(
        c("ModeName").first(), c("EffectiveStartedAt").first(),
        pl.len().alias("PlayerRows"),
        *[xuid.filter(c("TeamId") == t).n_unique().alias(f"Players{t}") for t in (0, 1)],
        *[fraction.filter(c("TeamId") == t).sum().alias(f"Exposure{t}") for t in (0, 1)],
        (xuid.n_unique() != pl.len()).alias("repeated_effective_player"),
        (~(fraction.is_finite() & (fraction > 0) & (fraction <= 1)).fill_null(False))
        .any().alias("invalid_participation"),
    ).with_columns(
        ((c("Players0") < 4) | (c("Players1") < 4)).alias("understaffed"),
        pl.any_horizontal([
            (c(f"Exposure{t}") - 4).abs() > TOLERANCE for t in (0, 1)
        ]).fill_null(True).alias("invalid_exposure"),
    )
    flags += ["repeated_effective_player", "invalid_participation", "understaffed", "invalid_exposure"]
    audit = summary.join(fragment_audit, on=GAME, how="inner", validate="1:1")
    if audit.height != summary.height or audit.height != fragment_audit.height:
        raise ValueError("Mismatch between fragment and effective game keys")
    rejected = (
        audit.filter(pl.any_horizontal(flags))
        .with_columns(pl.concat_str(
            [pl.when(c(k)).then(pl.lit(k)) for k in flags],
            separator="|", ignore_nulls=True
        ).alias("Reasons"))
        .drop(flags).sort(["EffectiveStartedAt"] + GAME)
    )
    clean = games.join(rejected.select(GAME), on=GAME, how="anti").sort(
        ["EffectiveStartedAt", "GuildId", "QueueNumber", "EffectiveGameIndexInSeries",
         "TeamId", "GamertagSnapshot", "XboxXuid"]
    )
    count = audit.height - rejected.height
    if clean["EffectiveMatchId"].n_unique() != count or clean.height + rejected["PlayerRows"].sum() != games.height:
        raise ValueError("Final match uniqueness or row accounting failed")
    print(f"Effective games: {audit.height:,} checked, {rejected.height:,} rejected, {count:,} retained")
    print("Rejection counts (a game can have several reasons):")
    for flag in flags:
        print(f"  {flag}: {audit[flag].sum():,}")
    return clean, rejected


def save_atomic(frame, path, *, csv=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        if csv:
            frame.write_csv(temp_path)
        else:
            frame.write_parquet(temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("leaderboard-production-export"))
    parser.add_argument("--guild-id", help="Keep only this Discord guild ID")
    parser.add_argument("--output", type=Path, default=Path("bigger_player_games_strict.parquet"))
    args = parser.parse_args()
    if args.output.suffix.lower() != ".parquet":
        parser.error("--output must be a .parquet file")
    player_games = load_players(args.directory, args.guild_id)

    # Flatten mode-specific objective statistics
    # ---------------------------------------------------------------------

    player_games = player_games.with_columns(

        # ================================================================
        # CAPTURE THE FLAG
        # ================================================================

        json_int(
            "$.CaptureTheFlagStats.FlagCaptureAssists",
            "CTF_FlagCaptureAssists",
        ),

        json_int(
            "$.CaptureTheFlagStats.FlagCaptures",
            "CTF_FlagCaptures",
        ),

        json_int(
            "$.CaptureTheFlagStats.FlagCarriersKilled",
            "CTF_FlagCarriersKilled",
        ),

        json_int(
            "$.CaptureTheFlagStats.FlagGrabs",
            "CTF_FlagGrabs",
        ),

        json_int(
            "$.CaptureTheFlagStats.FlagReturnersKilled",
            "CTF_FlagReturnersKilled",
        ),

        json_int(
            "$.CaptureTheFlagStats.FlagReturns",
            "CTF_FlagReturns",
        ),

        json_int(
            "$.CaptureTheFlagStats.FlagSecures",
            "CTF_FlagSecures",
        ),

        json_int(
            "$.CaptureTheFlagStats.FlagSteals",
            "CTF_FlagSteals",
        ),

        json_int(
            "$.CaptureTheFlagStats.KillsAsFlagCarrier",
            "CTF_KillsAsFlagCarrier",
        ),

        json_int(
            "$.CaptureTheFlagStats.KillsAsFlagReturner",
            "CTF_KillsAsFlagReturner",
        ),

        json_duration_seconds(
            "$.CaptureTheFlagStats.TimeAsFlagCarrier",
            "CTF_TimeAsFlagCarrierSeconds",
        ),


        # ================================================================
        # ODDBALL
        # ================================================================

        json_int(
            "$.OddballStats.KillsAsSkullCarrier",
            "Oddball_KillsAsSkullCarrier",
        ),

        json_int(
            "$.OddballStats.SkullCarriersKilled",
            "Oddball_SkullCarriersKilled",
        ),

        json_int(
            "$.OddballStats.SkullGrabs",
            "Oddball_SkullGrabs",
        ),

        json_int(
            "$.OddballStats.SkullScoringTicks",
            "Oddball_SkullScoringTicks",
        ),

        json_duration_seconds(
            "$.OddballStats.TimeAsSkullCarrier",
            "Oddball_TimeAsSkullCarrierSeconds",
        ),

        json_duration_seconds(
            "$.OddballStats.LongestTimeAsSkullCarrier",
            "Oddball_LongestCarrierTimeSeconds",
        ),


        # ================================================================
        # ZONES -- used by Strongholds / KOTH in this export
        # ================================================================

        json_int(
            "$.ZonesStats.StrongholdCaptures",
            "Zones_Captures",
        ),

        json_int(
            "$.ZonesStats.StrongholdDefensiveKills",
            "Zones_DefensiveKills",
        ),

        json_int(
            "$.ZonesStats.StrongholdOffensiveKills",
            "Zones_OffensiveKills",
        ),

        json_int(
            "$.ZonesStats.StrongholdSecures",
            "Zones_Secures",
        ),

        json_int(
            "$.ZonesStats.StrongholdScoringTicks",
            "Zones_ScoringTicks",
        ),

        json_duration_seconds(
            "$.ZonesStats.StrongholdOccupationTime",
            "Zones_OccupationTimeSeconds",
        ),
    )


    # ---------------------------------------------------------------------
    # Match-level derived quantities
    # ---------------------------------------------------------------------

    player_games = player_games.with_columns(

        # Match duration
        (pl.col("EndedAt") - pl.col("StartedAt"))
        .cast(pl.Float64)
        .alias("DurationSeconds"),

        # More readable timestamp
        pl.from_epoch(
            pl.col("StartedAt"),
            time_unit="s",
        ).alias("StartedAtDatetime"),

        # Score from THIS PLAYER'S perspective
        pl.when(pl.col("TeamId") == 0)
        .then(pl.col("Team0Score"))
        .when(pl.col("TeamId") == 1)
        .then(pl.col("Team1Score"))
        .otherwise(None)
        .alias("TeamScore"),

        pl.when(pl.col("TeamId") == 0)
        .then(pl.col("Team1Score"))
        .when(pl.col("TeamId") == 1)
        .then(pl.col("Team0Score"))
        .otherwise(None)
        .alias("OpponentScore"),
    )


    # ScoreDiff has to be calculated after TeamScore/OpponentScore exist.
    player_games = player_games.with_columns(

        (
            pl.col("TeamScore") -
            pl.col("OpponentScore")
        ).alias("ScoreDiff"),

        (
            pl.col("DurationSeconds") / 60.0
        ).alias("DurationMinutes"),
    )


    # ---------------------------------------------------------------------
    # Rate / efficiency features
    # ---------------------------------------------------------------------

    duration_min = pl.col("DurationMinutes")

    player_games = player_games.with_columns(

        pl.when(duration_min > 0)
        .then(pl.col("Kills") / duration_min)
        .otherwise(None)
        .alias("KillsPerMinute"),

        pl.when(duration_min > 0)
        .then(pl.col("Deaths") / duration_min)
        .otherwise(None)
        .alias("DeathsPerMinute"),

        pl.when(duration_min > 0)
        .then(pl.col("Assists") / duration_min)
        .otherwise(None)
        .alias("AssistsPerMinute"),

        pl.when(duration_min > 0)
        .then(pl.col("DamageDealt") / duration_min)
        .otherwise(None)
        .alias("DamageDealtPerMinute"),

        pl.when(duration_min > 0)
        .then(pl.col("DamageTaken") / duration_min)
        .otherwise(None)
        .alias("DamageTakenPerMinute"),

        pl.when(duration_min > 0)
        .then(pl.col("PersonalScore") / duration_min)
        .otherwise(None)
        .alias("PersonalScorePerMinute"),

        pl.when(pl.col("Kills") > 0)
        .then(
            pl.col("HeadshotKills") /
            pl.col("Kills")
        )
        .otherwise(0.0)
        .alias("HeadshotKillFraction"),

        # Fraction of the entire game the player spent on the objective.
        #
        # Leave null when ObjectiveTimeSeconds is non-applicable
        # (e.g. Slayer).
        pl.when(
            pl.col("ObjectiveTimeSeconds").is_not_null()
            & (pl.col("DurationSeconds") > 0)
        )
        .then(
            pl.col("ObjectiveTimeSeconds")
            / pl.col("DurationSeconds")
        )
        .otherwise(None)
        .alias("ObjectiveTimeFraction"),
    )


    # ---------------------------------------------------------------------
    # Explicit applicability flags
    #
    # Important distinction:
    #
    # CTF player with zero flag grabs:
    #     CTF_FlagGrabs = 0
    #     HasCTFStats = True
    #
    # Slayer player:
    #     CTF_FlagGrabs = null
    #     HasCTFStats = False
    # ---------------------------------------------------------------------

    player_games = player_games.with_columns(

        pl.col("CTF_FlagGrabs")
        .is_not_null()
        .alias("HasCTFStats"),

        pl.col("Oddball_SkullGrabs")
        .is_not_null()
        .alias("HasOddballStats"),

        pl.col("Zones_Captures")
        .is_not_null()
        .alias("HasZonesStats"),
    )


    player_games = player_games.with_columns(

        (
            pl.col("HasCTFStats")
            | pl.col("HasOddballStats")
            | pl.col("HasZonesStats")
        ).alias("HasObjectiveModeStats")
    )


    # ---------------------------------------------------------------------
    # Optional: put columns into a sensible canonical order
    # ---------------------------------------------------------------------

    column_order = [

        # -------------------------------------------------------------
        # Identity
        # -------------------------------------------------------------
        "MatchId",
        "XboxXuid",
        "GamertagSnapshot",
        "DiscordUserId",
        "GuildId",
        "QueueNumber",
        "QueueChannelId",
        "TeamId",
        "PresentAtBeginning",

        # -------------------------------------------------------------
        # Context
        # -------------------------------------------------------------
        "StartedAt",
        "StartedAtDatetime",
        "EndedAt",
        "DurationSeconds",
        "DurationMinutes",
        "GameIndexInSeries",
        "GameVariantCategory",
        "ModeName",
        "MapName",
        "MapAssetId",
        "MapVersionId",

        # -------------------------------------------------------------
        # Outcome
        # -------------------------------------------------------------
        "GameWon",
        "RankInMatch",
        "TeamScore",
        "OpponentScore",
        "ScoreDiff",
        "Team0Score",
        "Team1Score",

        # -------------------------------------------------------------
        # General performance
        # -------------------------------------------------------------
        "Kills",
        "Deaths",
        "Assists",
        "Kda",

        "KillsPerMinute",
        "DeathsPerMinute",
        "AssistsPerMinute",

        "DamageDealt",
        "DamageTaken",
        "DamageRatio",
        "DamageDealtPerMinute",
        "DamageTakenPerMinute",

        "AvgLifeSeconds",
        "AvgDamagePerLife",

        "HeadshotKills",
        "HeadshotKillFraction",

        "Accuracy",
        "ShotsHit",
        "ShotsFired",

        "PersonalScore",
        "PersonalScorePerMinute",

        # -------------------------------------------------------------
        # Generic objective stats
        # -------------------------------------------------------------
        "ObjectiveTimeSeconds",
        "ObjectiveTimeFraction",
        "ObjectiveTeamContribution",
        "ObjectiveGameContribution",

        # -------------------------------------------------------------
        # CTF
        # -------------------------------------------------------------
        "CTF_FlagGrabs",
        "CTF_FlagCaptures",
        "CTF_FlagReturns",
        "CTF_FlagSteals",
        "CTF_FlagSecures",
        "CTF_FlagCaptureAssists",
        "CTF_FlagCarriersKilled",
        "CTF_FlagReturnersKilled",
        "CTF_KillsAsFlagCarrier",
        "CTF_KillsAsFlagReturner",
        "CTF_TimeAsFlagCarrierSeconds",

        # -------------------------------------------------------------
        # Oddball
        # -------------------------------------------------------------
        "Oddball_SkullGrabs",
        "Oddball_TimeAsSkullCarrierSeconds",
        "Oddball_LongestCarrierTimeSeconds",
        "Oddball_KillsAsSkullCarrier",
        "Oddball_SkullCarriersKilled",
        "Oddball_SkullScoringTicks",

        # -------------------------------------------------------------
        # Zones / KOTH / Strongholds
        # -------------------------------------------------------------
        "Zones_Captures",
        "Zones_Secures",
        "Zones_OffensiveKills",
        "Zones_DefensiveKills",
        "Zones_OccupationTimeSeconds",
        "Zones_ScoringTicks",

        # -------------------------------------------------------------
        # Medals
        # -------------------------------------------------------------
        "MedalCount",
        "MedalPoints",
        "MythicMedalCount",
        "MedalsJson",

        # -------------------------------------------------------------
        # Applicability flags
        # -------------------------------------------------------------
        "HasCTFStats",
        "HasOddballStats",
        "HasZonesStats",
        "HasObjectiveModeStats",

        # Keep original JSON for debugging / future feature extraction
        "ObjectiveStatsJson",
    ]

    player_games = player_games.select(column_order)


    # ---------------------------------------------------------------------
    player_games = player_games.with_columns(
        (
            pl.col("EndedAt") - pl.col("StartedAt")
        )
        .cast(pl.Float64)
        .alias("_RawFragmentDurationSeconds")
    )

    unknown_xuids = [
        "2535432017422281",
        "2535465213602837",
        "2535447786964178",
        "2535458183167451",
        "2535454519408073",
        "2535429153129657",
        "2535409485739870",
        "2535448187710913",
        "2535422922995676",
    ]




    # ================================================================
    # 1. BUILD A ONE-ROW-PER-RAW-MATCH TABLE
    # ================================================================

    fragment_key = [
        "GuildId",
        "QueueNumber",
        "MatchId",
    ]

    series_key = [
        "GuildId",
        "QueueNumber",
    ]


    fragment_cols = [
        "GuildId",
        "QueueNumber",
        "MatchId",
        "GameIndexInSeries",
        "GameVariantCategory",
        "ModeName",
        "MapName",
        "MapAssetId",
        "MapVersionId",
        "Team0Score",
        "Team1Score",
        "StartedAt",
        "EndedAt",
        "_RawFragmentDurationSeconds",
    ]


    fragments = (
        player_games
        .select(fragment_cols)
        .unique(
            subset=fragment_key,
            keep="first",
        )
        .sort(
            [
                "GuildId",
                "QueueNumber",
                "GameIndexInSeries",
                "StartedAt",
            ]
        )
    )


    # ================================================================
    # 2. IDENTIFY ADJACENT SAME-MODE / SAME-MAP RESTART RUNS
    # ================================================================
    #
    # Example:
    #
    #   CTF Origin
    #   CTF Origin
    #   CTF Origin
    #   Slayer Recharge
    #   CTF Origin
    #
    # becomes:
    #
    #   restart run 1 = first three CTF Origin games
    #   restart run 2 = Slayer Recharge
    #   restart run 3 = final CTF Origin
    #
    # The later CTF is NOT merged because it is not adjacent.
    # ================================================================

    fragments = (
        fragments
        .with_columns(
            pl.col("ModeName")
            .shift(1)
            .over(series_key)
            .alias("_PreviousMode"),

            pl.col("MapName")
            .shift(1)
            .over(series_key)
            .alias("_PreviousMap"),
        )
        .with_columns(
            (
                pl.col("_PreviousMode").is_null()
                | (pl.col("ModeName") != pl.col("_PreviousMode"))
                | (pl.col("MapName") != pl.col("_PreviousMap"))
            )
            .alias("_StartsNewRestartRun")
        )
        .with_columns(
            pl.col("_StartsNewRestartRun")
            .cast(pl.Int64)
            .cum_sum()
            .over(series_key)
            .alias("RestartRun")
        )
        .drop(
            "_PreviousMode",
            "_PreviousMap",
            "_StartsNewRestartRun",
        )
    )


    run_key = [
        "GuildId",
        "QueueNumber",
        "RestartRun",
    ]


    # ================================================================
    # 3. GET INFORMATION ABOUT EACH RESTART RUN
    # ================================================================

    run_info = (
        fragments
        .group_by(
            run_key,
            maintain_order=True,
        )
        .agg(
            pl.len().alias("OriginalRestartFragmentCount"),

            pl.col("MatchId")
            .sort_by("GameIndexInSeries")
            .alias("OriginalMatchIds"),

            pl.col("MatchId")
            .sort_by("GameIndexInSeries")
            .last()
            .alias("FinalMatchId"),

            pl.col("GameIndexInSeries")
            .min()
            .alias("FirstOriginalGameIndex"),

            pl.col("GameIndexInSeries")
            .max()
            .alias("FinalGameIndexInSeries"),
        )
    )


    # ================================================================
    # 4. DETECT WRONG-TEAM RESTART RUNS
    # ================================================================
    #
    # If the same player/XUID appears for Team 0 in one fragment and
    # Team 1 in another fragment of the SAME restart run, assume this
    # was an immediate wrong-team restart sequence.
    #
    # USER-REQUESTED RULE:
    #
    #       THROW AWAY EVERYTHING EXCEPT THE FINAL FRAGMENT.
    #
    # Do NOT merge those earlier statistics.
    # ================================================================

    player_fragment_runs = (
        player_games
        .join(
            fragments.select(
                "GuildId",
                "QueueNumber",
                "MatchId",
                "RestartRun",
            ),
            on=[
                "GuildId",
                "QueueNumber",
                "MatchId",
            ],
            how="inner",
        )
    )


    wrong_team_runs = (
        player_fragment_runs
        .group_by(
            run_key + ["XboxXuid"]
        )
        .agg(
            pl.col("TeamId")
            .n_unique()
            .alias("_TeamCount")
        )
        .filter(
            pl.col("_TeamCount") > 1
        )
        .select(run_key)
        .unique()
        .with_columns(
            pl.lit(True).alias("HadWrongTeamRestart")
        )
    )


    run_info = (
        run_info
        .join(
            wrong_team_runs,
            on=run_key,
            how="left",
        )
        .with_columns(
            pl.col("HadWrongTeamRestart")
            .fill_null(False)
        )
    )


    # ================================================================
    # 5. DECIDE WHICH RAW FRAGMENTS TO KEEP
    # ================================================================

    fragments = (
        fragments
        .join(
            run_info.select(
                run_key
                + [
                    "FinalMatchId",
                    "OriginalRestartFragmentCount",
                    "HadWrongTeamRestart",
                    "OriginalMatchIds",
                ]
            ),
            on=run_key,
            how="left",
        )
        .with_columns(
            pl.when(
                pl.col("HadWrongTeamRestart")
            )
            .then(
                pl.col("MatchId") == pl.col("FinalMatchId")
            )
            .otherwise(True)
            .alias("KeepFragment")
        )
    )


    kept_fragments = (
        fragments
        .filter(
            pl.col("KeepFragment")
        )
    )


    # ================================================================
    # 6. BUILD EFFECTIVE MATCH METADATA
    # ================================================================

    kept_run_summary = (
        kept_fragments
        .group_by(
            run_key,
            maintain_order=True,
        )
        .agg(
            pl.len().alias("RestartFragmentCount"),

            pl.col("MatchId")
            .sort_by("GameIndexInSeries")
            .alias("MergedMatchIds"),

            pl.col("_RawFragmentDurationSeconds")
            .sum()
            .alias("ObservedPlaySeconds"),

            pl.col("StartedAt")
            .min()
            .alias("EffectiveStartedAt"),

            pl.col("EndedAt")
            .max()
            .alias("EffectiveEndedAt"),

            pl.col("GameIndexInSeries")
            .min()
            .alias("FirstKeptGameIndex"),

            pl.col("GameIndexInSeries")
            .max()
            .alias("FinalKeptGameIndex"),
        )
    )


    # Metadata/result from FINAL fragment only.
    final_fragment_metadata = (
        kept_fragments
        .filter(
            pl.col("MatchId") == pl.col("FinalMatchId")
        )
        .select(
            run_key
            + [
                "FinalMatchId",
                "GameVariantCategory",
                "ModeName",
                "MapName",
                "MapAssetId",
                "MapVersionId",
                "Team0Score",
                "Team1Score",
                "StartedAt",
                "EndedAt",
                "GameIndexInSeries",
            ]
        )
        .rename(
            {
                "StartedAt": "OfficialStartedAt",
                "EndedAt": "OfficialEndedAt",
                "GameIndexInSeries": "FinalRawGameIndexInSeries",
            }
        )
        .with_columns(
            (
                pl.col("OfficialEndedAt")
                - pl.col("OfficialStartedAt")
            )
            .cast(pl.Float64)
            .alias("OfficialMatchDurationSeconds")
        )
    )


    effective_matches = (
        kept_run_summary
        .join(
            run_info.select(
                run_key
                + [
                    "FinalMatchId",
                    "OriginalRestartFragmentCount",
                    "OriginalMatchIds",
                    "HadWrongTeamRestart",
                ]
            ),
            on=run_key,
            how="left",
        )
        .join(
            final_fragment_metadata,
            on=run_key + ["FinalMatchId"],
            how="left",
        )
        .with_columns(
            # Use the final raw MatchId as the canonical effective ID.
            pl.col("FinalMatchId")
            .alias("EffectiveMatchId"),

            (
                pl.col("OriginalRestartFragmentCount")
                - pl.col("RestartFragmentCount")
            )
            .alias("DroppedRestartFragments"),

            # RestartRun starts at 1, so make the effective series
            # index zero-based.
            (
                pl.col("RestartRun") - 1
            )
            .alias("EffectiveGameIndexInSeries"),
        )
    )


    # ================================================================
    # 7. MAP RAW PLAYER ROWS ONTO EFFECTIVE MATCHES
    # ================================================================

    fragment_mapping = (
        kept_fragments
        .select(
            "GuildId",
            "QueueNumber",
            "MatchId",
            "RestartRun",

            pl.col("FinalMatchId")
            .alias("EffectiveMatchId"),

            pl.col("GameIndexInSeries")
            .alias("_FragmentGameIndex"),

            pl.col("_RawFragmentDurationSeconds")
            .alias("_FragmentDurationSeconds"),
        )
    )


    work = (
        player_games
        .join(
            fragment_mapping,
            on=[
                "GuildId",
                "QueueNumber",
                "MatchId",
            ],
            how="inner",
        )
    )


    # ================================================================
    # 8. HELPER FOR NULLABLE SUMS
    # ================================================================
    #
    # This is important for mode-specific fields.
    #
    # CTF player with no flag grabs:
    #
    #       CTF_FlagGrabs = 0
    #
    # Slayer player:
    #
    #       CTF_FlagGrabs = null
    #
    # We want all-null -> null, NOT zero.
    # ================================================================

    def sum_or_null(column: str) -> pl.Expr:
        return (
            pl.when(
                pl.col(column)
                .is_not_null()
                .any()
            )
            .then(
                pl.col(column).sum()
            )
            .otherwise(None)
            .alias(column)
        )


    # Ordinary count-like quantities which can simply be summed.

    normal_sum_columns = [
        "PersonalScore",
        "Kills",
        "Deaths",
        "Assists",
        "HeadshotKills",
        "ShotsHit",
        "ShotsFired",
        "DamageDealt",
        "DamageTaken",
        "MedalCount",
        "MedalPoints",
        "MythicMedalCount",
    ]


    # Mode-specific / nullable quantities.

    nullable_sum_columns = [
        "ObjectiveTimeSeconds",

        # CTF
        "CTF_FlagCaptureAssists",
        "CTF_FlagCaptures",
        "CTF_FlagCarriersKilled",
        "CTF_FlagGrabs",
        "CTF_FlagReturnersKilled",
        "CTF_FlagReturns",
        "CTF_FlagSecures",
        "CTF_FlagSteals",
        "CTF_KillsAsFlagCarrier",
        "CTF_KillsAsFlagReturner",
        "CTF_TimeAsFlagCarrierSeconds",

        # Oddball
        "Oddball_KillsAsSkullCarrier",
        "Oddball_SkullCarriersKilled",
        "Oddball_SkullGrabs",
        "Oddball_SkullScoringTicks",
        "Oddball_TimeAsSkullCarrierSeconds",

        # Zones / KOTH / Strongholds
        "Zones_Captures",
        "Zones_DefensiveKills",
        "Zones_OffensiveKills",
        "Zones_Secures",
        "Zones_ScoringTicks",
        "Zones_OccupationTimeSeconds",
    ]


    # Only retain columns which actually exist.
    normal_sum_columns = [
        c for c in normal_sum_columns
        if c in work.columns
    ]

    nullable_sum_columns = [
        c for c in nullable_sum_columns
        if c in work.columns
    ]


    # ================================================================
    # 9. COLLAPSE EACH PLAYER ACROSS RESTART FRAGMENTS
    # ================================================================

    player_group_key = [
        "GuildId",
        "QueueNumber",
        "EffectiveMatchId",
        "XboxXuid",
        "TeamId",
    ]


    player_agg_expressions = [

        # Latest gamertag snapshot
        pl.col("GamertagSnapshot")
        .sort_by("_FragmentGameIndex")
        .last()
        .alias("GamertagSnapshot"),

        # Take most recent non-null Discord ID if available
        pl.col("DiscordUserId")
        .drop_nulls()
        .last()
        .alias("DiscordUserId"),

        # How many raw restart fragments did this player appear in?
        pl.len()
        .alias("PlayerFragmentCount"),

        # Total actual fragment exposure
        pl.col("_FragmentDurationSeconds")
        .sum()
        .alias("ParticipationSeconds"),

        # Useful for detecting substitute-in / substitute-out
        pl.col("_FragmentGameIndex")
        .min()
        .alias("PlayerFirstFragmentIndex"),

        pl.col("_FragmentGameIndex")
        .max()
        .alias("PlayerLastFragmentIndex"),

        # Last rank we observed for them
        pl.col("RankInMatch")
        .sort_by("_FragmentGameIndex")
        .last()
        .alias("RankInLastFragmentPlayed"),

        # Keep JSON fragments for future inspection if desired
        pl.col("ObjectiveStatsJson")
        .alias("ObjectiveStatsJsonFragments"),

        pl.col("MedalsJson")
        .alias("MedalsJsonFragments"),
    ]


    player_agg_expressions += [
        pl.col(c).sum().alias(c)
        for c in normal_sum_columns
    ]


    player_agg_expressions += [
        sum_or_null(c)
        for c in nullable_sum_columns
    ]


    # Oddball longest carrier streak should be MAX, not SUM.
    if "Oddball_LongestCarrierTimeSeconds" in work.columns:
        player_agg_expressions.append(
            pl.col("Oddball_LongestCarrierTimeSeconds")
            .max()
            .alias("Oddball_LongestCarrierTimeSeconds")
        )


    effective_player_games = (
        work
        .group_by(
            player_group_key,
            maintain_order=True,
        )
        .agg(
            player_agg_expressions
        )
    )

    # ================================================================
    # 10. ATTACH EFFECTIVE MATCH METADATA
    # ================================================================

    effective_player_games = (
        effective_player_games
        .join(
            effective_matches.select(
                "GuildId",
                "QueueNumber",
                "EffectiveMatchId",
                "RestartRun",

                "ModeName",
                "MapName",
                "MapAssetId",
                "MapVersionId",
                "GameVariantCategory",

                "EffectiveGameIndexInSeries",
                "FinalRawGameIndexInSeries",

                "EffectiveStartedAt",
                "EffectiveEndedAt",
                "OfficialStartedAt",
                "OfficialEndedAt",

                "ObservedPlaySeconds",
                "OfficialMatchDurationSeconds",

                "Team0Score",
                "Team1Score",

                "OriginalRestartFragmentCount",
                "RestartFragmentCount",
                "DroppedRestartFragments",

                "OriginalMatchIds",
                "MergedMatchIds",

                "HadWrongTeamRestart",

                "FirstKeptGameIndex",
                "FinalKeptGameIndex",
            ),
            on=[
                "GuildId",
                "QueueNumber",
                "EffectiveMatchId",
            ],
            how="left",
        )
    )


    # ================================================================
    # 11. OFFICIAL TEAM OUTCOME COMES FROM FINAL FRAGMENT
    # ================================================================
    #
    # This is preferable to summing or otherwise combining GameWon
    # across aborted fragments.
    # ================================================================

    final_match_map = (
        effective_matches
        .select(
            "GuildId",
            "QueueNumber",
            "EffectiveMatchId",
        )
        .rename(
            {
                "EffectiveMatchId": "MatchId",
            }
        )
        .with_columns(
            pl.col("MatchId")
            .alias("EffectiveMatchId")
        )
    )


    final_team_outcomes = (
        player_games
        .join(
            final_match_map,
            on=[
                "GuildId",
                "QueueNumber",
                "MatchId",
            ],
            how="inner",
        )
        .group_by(
            [
                "GuildId",
                "QueueNumber",
                "EffectiveMatchId",
                "TeamId",
            ]
        )
        .agg(
            pl.col("GameWon")
            .max()
            .alias("GameWon")
        )
    )


    effective_player_games = (
        effective_player_games
        .join(
            final_team_outcomes,
            on=[
                "GuildId",
                "QueueNumber",
                "EffectiveMatchId",
                "TeamId",
            ],
            how="left",
        )
    )


    # ================================================================
    # 12. DERIVE PARTICIPATION / SUBSTITUTION INFORMATION
    # ================================================================

    effective_player_games = (
        effective_player_games
        .with_columns(

            # Fraction of effective observed play in which this player
            # participated.
            (
                pl.col("ParticipationSeconds")
                / pl.col("ObservedPlaySeconds")
            )
            .alias("ParticipationFraction"),

            (
                pl.col("PlayerFirstFragmentIndex")
                == pl.col("FirstKeptGameIndex")
            )
            .alias("PresentAtBeginningEffective"),

            (
                pl.col("PlayerLastFragmentIndex")
                == pl.col("FinalKeptGameIndex")
            )
            .alias("PresentAtEndEffective"),
        )
        .with_columns(

            (
                ~pl.col("PresentAtBeginningEffective")
            )
            .alias("SubstituteIn"),

            (
                ~pl.col("PresentAtEndEffective")
            )
            .alias("SubstituteOut"),
        )
        .with_columns(

            (
                pl.col("SubstituteIn")
                | pl.col("SubstituteOut")
            )
            .alias("WasSubstituteOrSubstituted")
        )
    )


    # ================================================================
    # 13. RECOMPUTE ALL RATIOS FROM AGGREGATED COUNTS
    # ================================================================

    minutes_played = (
        pl.col("ParticipationSeconds") / 60.0
    )


    # Number of lives represented across fragments.
    #
    # In each raw fragment:
    #
    #       lives ~= deaths + 1
    #
    # so across N restart fragments:
    #
    #       total lives ~= total deaths + N
    #
    effective_player_games = (
        effective_player_games
        .with_columns(
            (
                pl.col("Deaths")
                + pl.col("PlayerFragmentCount")
            )
            .alias("_EstimatedLifeCount")
        )
        .with_columns(

            # Halo KDA convention seen in the exported values
            (
                pl.col("Kills")
                + pl.col("Assists") / 3.0
                - pl.col("Deaths")
            )
            .alias("Kda"),

            pl.when(
                pl.col("ShotsFired") > 0
            )
            .then(
                100.0
                * pl.col("ShotsHit")
                / pl.col("ShotsFired")
            )
            .otherwise(None)
            .alias("Accuracy"),

            pl.when(
                pl.col("DamageTaken") > 0
            )
            .then(
                pl.col("DamageDealt")
                / pl.col("DamageTaken")
            )
            .otherwise(None)
            .alias("DamageRatio"),

            pl.when(
                pl.col("_EstimatedLifeCount") > 0
            )
            .then(
                pl.col("ParticipationSeconds")
                / pl.col("_EstimatedLifeCount")
            )
            .otherwise(None)
            .alias("AvgLifeSeconds"),

            pl.when(
                pl.col("_EstimatedLifeCount") > 0
            )
            .then(
                pl.col("DamageDealt")
                / pl.col("_EstimatedLifeCount")
            )
            .otherwise(None)
            .alias("AvgDamagePerLife"),

            pl.when(
                pl.col("Kills") > 0
            )
            .then(
                pl.col("HeadshotKills")
                / pl.col("Kills")
            )
            .otherwise(0.0)
            .alias("HeadshotKillFraction"),
        )
    )


    # ================================================================
    # 14. PER-MINUTE RATES USE PLAYER PARTICIPATION TIME
    # ================================================================
    #
    # NOT total effective-match duration.
    # ================================================================

    effective_player_games = (
        effective_player_games
        .with_columns(

            pl.when(minutes_played > 0)
            .then(
                pl.col("Kills") / minutes_played
            )
            .otherwise(None)
            .alias("KillsPerMinute"),

            pl.when(minutes_played > 0)
            .then(
                pl.col("Deaths") / minutes_played
            )
            .otherwise(None)
            .alias("DeathsPerMinute"),

            pl.when(minutes_played > 0)
            .then(
                pl.col("Assists") / minutes_played
            )
            .otherwise(None)
            .alias("AssistsPerMinute"),

            pl.when(minutes_played > 0)
            .then(
                pl.col("DamageDealt") / minutes_played
            )
            .otherwise(None)
            .alias("DamageDealtPerMinute"),

            pl.when(minutes_played > 0)
            .then(
                pl.col("DamageTaken") / minutes_played
            )
            .otherwise(None)
            .alias("DamageTakenPerMinute"),

            pl.when(minutes_played > 0)
            .then(
                pl.col("PersonalScore") / minutes_played
            )
            .otherwise(None)
            .alias("PersonalScorePerMinute"),
        )
    )


    # ================================================================
    # 15. IDENTIFY WHICH OBJECTIVE FAMILY APPLIES
    # ================================================================

    effective_player_games = (
        effective_player_games
        .with_columns(

            pl.col("CTF_FlagGrabs")
            .is_not_null()
            .alias("HasCTFStats"),

            pl.col("Oddball_SkullGrabs")
            .is_not_null()
            .alias("HasOddballStats"),

            pl.col("Zones_Captures")
            .is_not_null()
            .alias("HasZonesStats"),
        )
        .with_columns(
            (
                pl.col("HasCTFStats")
                | pl.col("HasOddballStats")
                | pl.col("HasZonesStats")
            )
            .alias("HasObjectiveModeStats")
        )
    )


    # ================================================================
    # 16. RECOMPUTE OBJECTIVE CONTRIBUTIONS
    # ================================================================
    #
    # Do NOT add ObjectiveTeamContribution values across fragments.
    #
    # Instead:
    #
    # player objective time / effective team objective time
    #
    # and:
    #
    # player objective time / entire effective game objective time
    # ================================================================


    team_objective_totals = (
        effective_player_games
        .group_by(
            [
                "GuildId",
                "QueueNumber",
                "EffectiveMatchId",
                "TeamId",
            ]
        )
        .agg(
            sum_or_null(
                "ObjectiveTimeSeconds"
            ).alias("_TeamObjectiveTimeTotal")
        )
    )


    game_objective_totals = (
        effective_player_games
        .group_by(
            [
                "GuildId",
                "QueueNumber",
                "EffectiveMatchId",
            ]
        )
        .agg(
            sum_or_null(
                "ObjectiveTimeSeconds"
            ).alias("_GameObjectiveTimeTotal")
        )
    )


    effective_player_games = (
        effective_player_games
        .join(
            team_objective_totals,
            on=[
                "GuildId",
                "QueueNumber",
                "EffectiveMatchId",
                "TeamId",
            ],
            how="left",
        )
        .join(
            game_objective_totals,
            on=[
                "GuildId",
                "QueueNumber",
                "EffectiveMatchId",
            ],
            how="left",
        )
    )


    effective_player_games = (
        effective_player_games
        .with_columns(

            # Team contribution
            pl.when(
                ~pl.col("HasObjectiveModeStats")
            )
            .then(None)

            .when(
                pl.col("_TeamObjectiveTimeTotal") > 0
            )
            .then(
                pl.col("ObjectiveTimeSeconds")
                .fill_null(0.0)
                / pl.col("_TeamObjectiveTimeTotal")
            )
            .otherwise(0.0)
            .alias("ObjectiveTeamContribution"),


            # Whole-game contribution
            pl.when(
                ~pl.col("HasObjectiveModeStats")
            )
            .then(None)

            .when(
                pl.col("_GameObjectiveTimeTotal") > 0
            )
            .then(
                pl.col("ObjectiveTimeSeconds")
                .fill_null(0.0)
                / pl.col("_GameObjectiveTimeTotal")
            )
            .otherwise(0.0)
            .alias("ObjectiveGameContribution"),


            # Fraction of this PLAYER'S participation spent on objective
            pl.when(
                pl.col("HasObjectiveModeStats")
                & (pl.col("ParticipationSeconds") > 0)
            )
            .then(
                pl.col("ObjectiveTimeSeconds")
                .fill_null(0.0)
                / pl.col("ParticipationSeconds")
            )
            .otherwise(None)
            .alias("ObjectiveTimeFraction"),
        )
    )


    # ================================================================
    # 17. TEAM SCORE FROM PLAYER'S PERSPECTIVE
    # ================================================================

    effective_player_games = (
        effective_player_games
        .with_columns(

            pl.when(
                pl.col("TeamId") == 0
            )
            .then(
                pl.col("Team0Score")
            )
            .when(
                pl.col("TeamId") == 1
            )
            .then(
                pl.col("Team1Score")
            )
            .otherwise(None)
            .alias("TeamScore"),


            pl.when(
                pl.col("TeamId") == 0
            )
            .then(
                pl.col("Team1Score")
            )
            .when(
                pl.col("TeamId") == 1
            )
            .then(
                pl.col("Team0Score")
            )
            .otherwise(None)
            .alias("OpponentScore"),
        )
        .with_columns(
            (
                pl.col("TeamScore")
                - pl.col("OpponentScore")
            )
            .alias("ScoreDiff")
        )
    )


    # ================================================================
    # 18. DATETIME / CONVENIENCE FIELDS
    # ================================================================

    effective_player_games = (
        effective_player_games
        .with_columns(

            pl.from_epoch(
                pl.col("EffectiveStartedAt"),
                time_unit="s",
            )
            .alias("StartedAtDatetime"),

            # Keep a generic DurationSeconds too.
            # Here it means all retained observed play, including genuine
            # restart fragments.
            pl.col("ObservedPlaySeconds")
            .alias("DurationSeconds"),

            (
                pl.col("ObservedPlaySeconds") / 60.0
            )
            .alias("DurationMinutes"),
        )
    )


    # ================================================================
    # 19. TEAM-LEVEL SUBSTITUTION / EXPOSURE AUDIT VALUES
    # ================================================================

    team_exposure = (
        effective_player_games
        .group_by(
            [
                "GuildId",
                "QueueNumber",
                "EffectiveMatchId",
                "TeamId",
            ]
        )
        .agg(
            pl.col("XboxXuid")
            .n_unique()
            .alias("TeamUniquePlayers"),

            pl.col("ParticipationFraction")
            .sum()
            .alias("TeamEquivalentPlayerExposure"),

            (
                pl.col("ParticipationFraction") < 0.999999
            )
            .any()
            .alias("_TeamHasPartialPlayer"),
        )
        .with_columns(
            (
                (pl.col("TeamUniquePlayers") > 4)
                | pl.col("_TeamHasPartialPlayer")
            )
            .alias("TeamHadSubstitution")
        )
        .drop(
            "_TeamHasPartialPlayer"
        )
    )


    effective_player_games = (
        effective_player_games
        .join(
            team_exposure,
            on=[
                "GuildId",
                "QueueNumber",
                "EffectiveMatchId",
                "TeamId",
            ],
            how="left",
        )
    )


    # ================================================================
    # 20. Validate before saving. Keep the original notebook schema.
    effective_player_games = effective_player_games.drop(
        "_EstimatedLifeCount", "_TeamObjectiveTimeTotal", "_GameObjectiveTimeTotal"
    )
    print(f"Wrong-team restart runs reduced to final fragment: {wrong_team_runs.height:,}")
    clean, rejected = strict_filter(work, effective_player_games, unknown_xuids)
    report = args.output.with_name(args.output.stem + "_rejected.csv")
    save_atomic(rejected, report, csv=True)
    print(f"Rejection report: {report}")
    if clean.is_empty():
        raise SystemExit("No valid games. No parquet written. Any existing parquet is unchanged.")
    save_atomic(clean, args.output)
    print(f"Saved {clean.height:,} player rows to {args.output}")


if __name__ == "__main__":
    main()
