"""Build the Halo v4.3 player-game parquet from a leaderboard CSV export.

Run with Python and Polars installed:
    python create_df_csv.py leaderboard-production-export
    python create_df_csv.py samples --output sample.parquet
    python create_df_csv.py leaderboard-production-export --guild-id 1238795949266964560

By default all guilds are included, as in create_df.py. Use complete exports
for training. The output path is relative to the working directory.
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
    if players["XboxXuid"].null_count():
        raise ValueError("Missing XboxXuid in player data")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("leaderboard-production-export"))
    parser.add_argument("--guild-id", help="Keep only this Discord guild ID")
    parser.add_argument("--output", type=Path, default=Path("bigger_player_games_Dec2026.parquet"))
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
    # Sanity checks
    # ---------------------------------------------------------------------

    # There should be exactly one row per player per match.
    duplicates = (
        player_games
        .group_by(["MatchId", "XboxXuid"])
        .len()
        .filter(pl.col("len") > 1)
    )

    if duplicates.height > 0:
        print("WARNING: duplicate player-match rows found:")
        print(duplicates)
    else:
        print("✓ One row per player-match")


    print(
        f"{player_games.height:,} player-games, "
        f"{player_games['MatchId'].n_unique():,} matches, "
        f"{player_games['XboxXuid'].n_unique():,} unique players"
    )

    print(player_games.head())


    #
    # ================================================================
    # INPUT
    # ================================================================
    #
    # Assumes `player_games` already exists from the previous canonical
    # dataframe builder and contains one row per player per raw MatchId.
    #
    # In particular, it should contain:
    #
    #   MatchId
    #   GuildId
    #   QueueNumber
    #   XboxXuid
    #   TeamId
    #   GameIndexInSeries
    #   ModeName
    #   MapName
    #   StartedAt
    #   EndedAt
    #
    # plus the ordinary stats and flattened objective fields.
    #
    # This code produces:
    #
    #   effective_player_games
    #
    # which is what we finally write to Parquet.
    # ================================================================


    # ------------------------------------------------
    # Ensure each raw fragment has a duration
    # ------------------------------------------------

    player_games = player_games.with_columns(
        (
            pl.col("EndedAt") - pl.col("StartedAt")
        )
        .cast(pl.Float64)
        .alias("_RawFragmentDurationSeconds")
    )

    player_games = player_games.filter(
        ~(
            (pl.col("GamertagSnapshot") == "Unknown")
            & (pl.col("PresentAtBeginning") == 0)
            & (pl.col("Kills") == 0)
            & (pl.col("Deaths") == 0)
            & (pl.col("Assists") == 0)
            & (pl.col("DamageDealt") == 0)
            & (pl.col("DamageTaken") == 0)
            & (pl.col("ShotsFired") == 0)
            & (pl.col("PersonalScore") == 0)
        )
    )

    unknown_rows = (
        player_games
        .filter(pl.col("GamertagSnapshot") == "Unknown")
        .select(
            "MatchId",
            "XboxXuid",
            "GamertagSnapshot",
            "PresentAtBeginning",
            "TeamId",
            "Kills",
            "Deaths",
            "Assists",
            "DamageDealt",
            "DamageTaken",
            "PersonalScore",
        )
    )

    with pl.Config(tbl_rows=-1):
        print(unknown_rows)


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
    # REMOVE 1v1 AND 2v2 MATCHES ENTIRELY
    # ================================================================
    #
    # A match is removed if:
    #
    #   Team 0 vs Team 1 has exactly:
    #       1 vs 1
    #   OR
    #       2 vs 2
    #
    # The complete effective match is removed, not just individual rows.
    #
    # GuildId is included so this is safe across multiple Discord guilds.
    # ================================================================


    match_key = [
        "GuildId",
        "EffectiveMatchId",
    ]


    # ------------------------------------------------
    # Count unique physical players on each team
    # ------------------------------------------------

    match_team_sizes = (
        effective_player_games

        # Only normal opposing teams matter here
        .filter(
            pl.col("TeamId")
            .is_in(
                [
                    0,
                    1,
                ]
            )
        )

        .group_by(
            match_key
            +
            [
                "TeamId",
            ]
        )

        .agg(
            pl.col("XboxXuid")
            .n_unique()
            .alias(
                "TeamPlayers"
            )
        )
    )


    # ------------------------------------------------
    # Put Team 0 and Team 1 sizes onto one row per match
    # ------------------------------------------------

    match_sizes = (
        match_team_sizes

        .group_by(
            match_key
        )

        .agg(

            pl.when(
                pl.col("TeamId")
                ==
                0
            )
            .then(
                pl.col("TeamPlayers")
            )
            .otherwise(None)
            .max()
            .alias(
                "Team0Players"
            ),


            pl.when(
                pl.col("TeamId")
                ==
                1
            )
            .then(
                pl.col("TeamPlayers")
            )
            .otherwise(None)
            .max()
            .alias(
                "Team1Players"
            ),
        )
    )


    # ------------------------------------------------
    # Identify exact 1v1 and 2v2 matches
    # ------------------------------------------------

    small_matches = (
        match_sizes

        .filter(

            (
                (
                    pl.col("Team0Players")
                    ==
                    1
                )
                &
                (
                    pl.col("Team1Players")
                    ==
                    1
                )
            )

            |

            (
                (
                    pl.col("Team0Players")
                    ==
                    2
                )
                &
                (
                    pl.col("Team1Players")
                    ==
                    2
                )
            )
        )

        .with_columns(
            pl.when(
                pl.col("Team0Players")
                ==
                1
            )
            .then(
                pl.lit("1v1")
            )
            .otherwise(
                pl.lit("2v2")
            )
            .alias(
                "SmallMatchType"
            )
        )
    )


    # ------------------------------------------------
    # Audit what is about to be removed
    # ------------------------------------------------

    print()
    print(
        "SMALL MATCHES TO REMOVE:"
    )

    print(
        small_matches
        .group_by(
            "SmallMatchType"
        )
        .agg(
            pl.len()
            .alias(
                "Matches"
            )
        )
        .sort(
            "SmallMatchType"
        )
    )


    print()

    with pl.Config(
        tbl_rows=100,
        tbl_cols=-1,
    ):

        print(
            small_matches
            .select(
                [
                    "GuildId",
                    "EffectiveMatchId",
                    "Team0Players",
                    "Team1Players",
                    "SmallMatchType",
                ]
            )
        )


    # ------------------------------------------------
    # Remove every player row belonging to those matches
    # ------------------------------------------------

    small_match_keys = (
        small_matches

        .select(
            match_key
        )

        .unique()

        .with_columns(
            pl.lit(True)
            .alias(
                "_RemoveSmallMatch"
            )
        )
    )


    rows_before = (
        effective_player_games.height
    )

    games_before = (
        effective_player_games

        .select(
            match_key
        )

        .unique()

        .height
    )


    effective_player_games = (
        effective_player_games

        .join(
            small_match_keys,
            on=match_key,
            how="left",
        )

        .filter(
            pl.col(
                "_RemoveSmallMatch"
            )
            .is_null()
        )

        .drop(
            "_RemoveSmallMatch"
        )
    )


    rows_after = (
        effective_player_games.height
    )

    games_after = (
        effective_player_games

        .select(
            match_key
        )

        .unique()

        .height
    )


    print()
    print(
        "SMALL-MATCH FILTER:"
    )

    print(
        f"  Removed matches: "
        f"{games_before - games_after:,}"
    )

    print(
        f"  Removed player rows: "
        f"{rows_before - rows_after:,}"
    )

    print(
        f"  Remaining matches: "
        f"{games_after:,}"
    )

    print(
        f"  Remaining player rows: "
        f"{rows_after:,}"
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
    # 20. IMPORTANT AUDIT:
    #     NO PLAYER SHOULD NOW BE ON BOTH TEAMS
    # ================================================================
    #
    # Because any restart run with a team-switch was reduced to ONLY
    # its final fragment, this should now be empty.
    # ================================================================

    post_clean_team_switches = (
        effective_player_games
        .group_by(
            [
                "GuildId",
                "QueueNumber",
                "EffectiveMatchId",
                "XboxXuid",
            ]
        )
        .agg(
            pl.col("TeamId")
            .n_unique()
            .alias("TeamCount")
        )
        .filter(
            pl.col("TeamCount") > 1
        )
    )


    if post_clean_team_switches.height > 0:
        print(
            "ERROR: players still found on both teams after "
            "wrong-team restart cleaning:"
        )
        print(post_clean_team_switches)

        raise ValueError(
            "Wrong-team restart cleaning failed."
        )
    else:
        print(
            "✓ No players appear on both teams in an effective match."
        )


    # ================================================================
    # 21. EXPOSURE SANITY CHECK
    # ================================================================
    #
    # For a properly represented 4v4:
    #
    #       sum(participation weights) ~= 4
    #
    # even if five or more unique people appeared because of subs.
    #
    # Example:
    #
    #   A  1.00
    #   B  1.00
    #   C  1.00
    #   D  0.25
    #   E  0.75
    #
    # sum = 4.00
    # ================================================================

    exposure_audit = (
        team_exposure
        .with_columns(
            (
                pl.col("TeamEquivalentPlayerExposure")
                - 4.0
            )
            .abs()
            .alias("ExposureError")
        )
        .filter(
            pl.col("ExposureError") > 0.01
        )
        .sort(
            "ExposureError",
            descending=True,
        )
    )


    print()
    print(
        f"Raw matches/fragments: "
        f"{player_games['MatchId'].n_unique():,}"
    )

    print(
        f"Effective matches: "
        f"{effective_player_games['EffectiveMatchId'].n_unique():,}"
    )

    print(
        f"Wrong-team restart runs reduced to final fragment: "
        f"{wrong_team_runs.height:,}"
    )

    print(
        f"Player-effective-match rows: "
        f"{effective_player_games.height:,}"
    )


    if exposure_audit.height == 0:
        print(
            "✓ All team exposure sums are approximately 4.0."
        )
    else:
        print()
        print(
            "WARNING: Some effective teams do not have exposure ≈ 4."
        )
        print(
            "These are worth inspecting for incomplete player data, "
            "mid-fragment substitutions, or other unusual cases."
        )

        print(
            exposure_audit.head(30)
        )


    # ================================================================
    # 22. REMOVE TEMPORARY INTERNAL COLUMNS
    # ================================================================

    effective_player_games = (
        effective_player_games
        .drop(
            "_EstimatedLifeCount",
            "_TeamObjectiveTimeTotal",
            "_GameObjectiveTimeTotal",
        )
    )


    # ================================================================
    # 23. SORT CHRONOLOGICALLY
    # ================================================================

    effective_player_games = (
        effective_player_games
        .sort(
            [
                "EffectiveStartedAt",
                "QueueNumber",
                "EffectiveGameIndexInSeries",
                "TeamId",
                "GamertagSnapshot",
            ]
        )
    )


    unknown_game_counts = (
        effective_player_games
        .filter(
            pl.col("XboxXuid").is_in(unknown_xuids)
        )
        .group_by("XboxXuid")
        .agg(
            pl.col("EffectiveMatchId")
            .n_unique()
            .alias("GamesPlayed")
        )
        .sort("GamesPlayed", descending=True)
    )

    print(unknown_game_counts)

    # ================================================================
    # REMOVE ANY EFFECTIVE MATCH CONTAINING AN UNKNOWN PLAYER
    # ================================================================

    unknown_match_key = [
        "GuildId",
        "QueueNumber",
        "EffectiveMatchId",
    ]


    # ------------------------------------------------
    # Detect unknown players.
    #
    # We use BOTH:
    #
    #   1. Known bad/placeholder XUIDs
    #   2. Any gamertag variation that normalises to "unknown"
    #
    # Examples caught:
    #
    #   Unknown
    #   unknown
    #   UNKNOWN
    #   *Unknown*
    #   (Unknown)
    #   Unknown!
    # ------------------------------------------------

    is_unknown_player = (
        pl.col("XboxXuid")
        .cast(pl.String)
        .is_in(
            unknown_xuids
        )

        |

        (
            pl.col("GamertagSnapshot")
            .cast(pl.String)
            .str.to_lowercase()
            .str.replace_all(
                r"[^a-z0-9]+",
                "",
            )
            ==
            "unknown"
        )
    )


    # ------------------------------------------------
    # Audit unknown-player rows
    # ------------------------------------------------

    unknown_player_rows = (
        effective_player_games
        .filter(
            is_unknown_player
        )
    )


    print()
    print(
        "UNKNOWN PLAYERS FOUND:"
    )

    print(
        unknown_player_rows
        .group_by(
            [
                "XboxXuid",
                "GamertagSnapshot",
            ]
        )
        .agg(
            pl.col(
                "EffectiveMatchId"
            )
            .n_unique()
            .alias(
                "GamesPlayed"
            )
        )
        .sort(
            "GamesPlayed",
            descending=True,
        )
    )


    # ------------------------------------------------
    # Find ENTIRE effective matches containing any unknown
    # ------------------------------------------------

    bad_unknown_matches = (
        unknown_player_rows

        .select(
            unknown_match_key
        )

        .unique()

        .with_columns(
            pl.lit(True)
            .alias(
                "_ContainsUnknownPlayer"
            )
        )
    )


    rows_before_unknown_filter = (
        effective_player_games.height
    )

    games_before_unknown_filter = (
        effective_player_games
        .select(
            unknown_match_key
        )
        .unique()
        .height
    )


    # ------------------------------------------------
    # Remove every row from those matches
    # ------------------------------------------------

    effective_player_games = (
        effective_player_games

        .join(
            bad_unknown_matches,
            on=unknown_match_key,
            how="left",
        )

        .filter(
            pl.col(
                "_ContainsUnknownPlayer"
            )
            .is_null()
        )

        .drop(
            "_ContainsUnknownPlayer"
        )
    )


    rows_after_unknown_filter = (
        effective_player_games.height
    )

    games_after_unknown_filter = (
        effective_player_games
        .select(
            unknown_match_key
        )
        .unique()
        .height
    )


    print()
    print(
        "UNKNOWN-PLAYER MATCH FILTER:"
    )

    print(
        f"  Removed matches: "
        f"{games_before_unknown_filter - games_after_unknown_filter:,}"
    )

    print(
        f"  Removed player rows: "
        f"{rows_before_unknown_filter - rows_after_unknown_filter:,}"
    )

    print(
        f"  Remaining matches: "
        f"{games_after_unknown_filter:,}"
    )

    print(
        f"  Remaining player rows: "
        f"{rows_after_unknown_filter:,}"
    )


    # ------------------------------------------------
    # Final sanity check
    # ------------------------------------------------

    remaining_unknowns = (
        effective_player_games
        .filter(
            (
                pl.col("XboxXuid")
                .cast(pl.String)
                .is_in(
                    unknown_xuids
                )
            )
            |
            (
                pl.col("GamertagSnapshot")
                .cast(pl.String)
                .str.to_lowercase()
                .str.replace_all(
                    r"[^a-z0-9]+",
                    "",
                )
                ==
                "unknown"
            )
        )
    )


    print(
        f"Remaining Unknown rows: "
        f"{remaining_unknowns.height}"
    )


    if remaining_unknowns.height > 0:

        raise ValueError(
            "Unknown players remain after "
            "unknown-match filtering."
        )


    remaining_unknowns = (
        effective_player_games
        .filter(
            pl.col("GamertagSnapshot") == "Unknown"
        )
    )

    print(
        f"Remaining Unknown rows: "
        f"{remaining_unknowns.height}"
    )

    # ================================================================
    # 24. WRITE FINAL CANONICAL PARQUET
    # ================================================================

    if effective_player_games.is_empty():
        raise ValueError("No effective player rows survived cleaning.")
    one_sided = (
        effective_player_games.group_by("GuildId", "QueueNumber", "EffectiveMatchId")
        .agg(pl.col("TeamId").drop_nulls().n_unique().alias("teams"))
        .filter(pl.col("teams") < 2)
    )
    if one_sided.height:
        print(f"WARNING: {one_sided.height} effective matches have fewer than two teams. "
              "They are retained for parity with create_df.py. Check for truncated exports before training.")
        print(one_sided.head(5))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        effective_player_games.write_parquet(temp_path)
        os.replace(temp_path, args.output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Saved {effective_player_games.height:,} player rows to {args.output}")


if __name__ == "__main__":
    main()
