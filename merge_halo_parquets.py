"""Merge two Halo v4.3 player-game parquets using whole games. Python 3.10+, Polars.

python merge_halo_parquets.py bigger_player_games.parquet bigger_player_games_Dec2026.parquet

By default, the merger uses every guild from both exports, including guilds
present in only one export. Use --guild-id to restrict the merge to a single
guild present in both exports.
No account aliases or notebook exclusions are applied here. Raw per-fragment
names, team rosters and individual win flags lost in aggregation cannot be
revalidated.
"""
import argparse
from collections import defaultdict, Counter
from datetime import datetime, timezone, timedelta
import math
from pathlib import Path
import os
import tempfile
import polars as pl

KEY = ["GuildId", "QueueNumber", "EffectiveMatchId"]
BAD = set("""2535432017422281 2535465213602837 2535447786964178 2535458183167451
2535454519408073 2535429153129657 2535409485739870 2535448187710913 2535422922995676""".split())
PERTH = timezone(timedelta(hours=8))
FIELDS = """XboxXuid GamertagSnapshot TeamId GameWon ParticipationFraction ParticipationSeconds
ObservedPlaySeconds RestartFragmentCount EffectiveStartedAt EffectiveEndedAt MergedMatchIds
OriginalMatchIds ModeName MapName Kills Deaths Assists DamageDealt DamageTaken
ObjectiveTimeSeconds AvgLifeSeconds AvgDamagePerLife KillsPerMinute DamageDealtPerMinute
PlayerFirstFragmentIndex PlayerLastFragmentIndex""".split()


def day(t):
    return datetime.fromtimestamp(t, PERTH).date().isoformat() if t is not None else ""


def positive(x):
    return x is not None and math.isfinite(x) and x > 0


def inspect_game(key, rows):
    guild, queue, mid = key
    r = rows[0]
    errors = []
    roster = [str(p["XboxXuid"] or "").strip() for p in rows]
    if len(set(roster)) != len(rows):
        errors.append("duplicate_player")
    for uid, p in zip(roster, rows):
        tag = "".join(ch for ch in (p["GamertagSnapshot"] or "").lower() if ch.isalnum())
        if not uid.isdecimal() or not uid.strip("0") or uid in BAD or tag in ("", "unknown"):
            errors.append("unknown_identity")
            break
    if {p["TeamId"] for p in rows} != {0, 1}:
        errors.append("invalid_teams")
    if any(len({str(p[k]) for p in rows}) != 1 for k in (
        "MergedMatchIds", "OriginalMatchIds", "RestartFragmentCount", "EffectiveStartedAt",
        "EffectiveEndedAt", "ObservedPlaySeconds", "MapName", "ModeName"
    )):
        errors.append("inconsistent_metadata")
    merged = r["MergedMatchIds"] or []
    original = r["OriginalMatchIds"] or []
    if (not merged or mid not in merged or len(merged) != len(set(merged))
            or len(merged) != r["RestartFragmentCount"] or not set(merged) <= set(original)
            or not all(original) or len(original) != len(set(original))):
        errors.append("bad_fragment_ids")
    duration = r["ObservedPlaySeconds"]
    if (not positive(duration) or not positive(r["EffectiveStartedAt"])
            or not positive(r["EffectiveEndedAt"]) or r["EffectiveEndedAt"] <= r["EffectiveStartedAt"]):
        errors.append("invalid_time")
    if any(not positive(p["ParticipationFraction"]) or p["ParticipationFraction"] > 1
           or not positive(p["ParticipationSeconds"]) or not positive(duration)
           or not math.isclose(p["ParticipationSeconds"]/duration, p["ParticipationFraction"], abs_tol=1e-7)
           for p in rows):
        errors.append("invalid_participation")
    wins = []
    for team in (0, 1):
        side = [p for p in rows if p["TeamId"] == team]
        if len({p["XboxXuid"] for p in side}) < 4:
            errors.append("understaffed")
        if abs(sum(p["ParticipationFraction"] or 0 for p in side) - 4) > .01:
            errors.append("invalid_exposure")
        wins.append({p["GameWon"] for p in side})
    if wins not in ([{0}, {1}], [{1}, {0}]):
        errors.append("invalid_result")
    return dict(key=key, time=r["EffectiveStartedAt"], errors=sorted(set(errors)),
                ids=set(original) | set(merged) | {mid}, n=len(rows))


def index(df):
    groups = defaultdict(list)
    for row in df.select(KEY + FIELDS).iter_rows(named=True):
        groups[tuple(row[k] for k in KEY)].append(row)
    result = {}
    for key, rows in groups.items():
        g = inspect_game(key, rows)
        result.setdefault(key[2], []).append(g)
    return result


def differences(old, new):
    # Compare aligned player rows, including stats beyond the model inputs.
    # Omit large JSON payloads and treat numeric floating noise as equal.
    cols = [k for k in new.columns if "json" not in k.lower()]
    def values(df):
        out = defaultdict(list)
        for row in df.select(cols).sort("EffectiveMatchId", "XboxXuid", "TeamId").iter_rows():
            out[row[mid_index]].append(row)
        return out
    mid_index = cols.index("EffectiveMatchId")
    a, b = values(old), values(new)
    def equal(x, y):
        if isinstance(x, float) and isinstance(y, float):
            return math.isclose(x, y, abs_tol=1e-8) or (math.isnan(x) and math.isnan(y))
        return x == y
    changes = {}
    for mid in a.keys() & b.keys():
        if len(a[mid]) != len(b[mid]):
            changes[mid] = "row_count"
        else:
            diff = {cols[i] for p, q in zip(a[mid], b[mid])
                    for i, (x, y) in enumerate(zip(p, q)) if not equal(x, y)}
            if diff:
                changes[mid] = "|".join(sorted(diff))
    return changes


def save(df, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        if path.suffix == ".csv":
            df.write_csv(temp)
        else:
            df.write_parquet(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path, nargs="?", default=Path("bigger_player_games.parquet"))
    parser.add_argument("new", type=Path, nargs="?", default=Path("bigger_player_games_Dec2026.parquet"))
    parser.add_argument("--output", type=Path, default=Path("bigger_player_games_combined.parquet"))
    parser.add_argument("--guild-id", help="Merge this guild from both exports")
    args = parser.parse_args()
    out = args.output
    if out.suffix != ".parquet" or len({p.resolve() for p in (args.old, args.new, out)}) != 3:
        parser.error("Provide two distinct inputs and a separate .parquet output")
    old, new = pl.read_parquet(args.old), pl.read_parquet(args.new)
    if dict(old.schema) != dict(new.schema):
        raise ValueError("Input schemas differ. Check column names and types.")
    old = old.select(new.columns)
    old_guilds = set(old["GuildId"].cast(pl.String).drop_nulls().unique())
    new_guilds = set(new["GuildId"].cast(pl.String).drop_nulls().unique())
    print(f"Old export guilds: {', '.join(sorted(old_guilds)) or '(none)'}")
    print(f"New export guilds: {', '.join(sorted(new_guilds)) or '(none)'}")
    guild_id = args.guild_id
    if guild_id is None:
        print(f"Using all {len(old_guilds | new_guilds)} guilds from both exports.")
    else:
        shared_guilds = old_guilds & new_guilds
        if guild_id not in shared_guilds:
            parser.error(f"Guild {guild_id} must be present in both exports. "
                         f"Shared guilds: {', '.join(sorted(shared_guilds)) or '(none)'}")
        old_count, new_count = old.height, new.height
        old = old.filter(pl.col("GuildId").cast(pl.String) == guild_id)
        new = new.filter(pl.col("GuildId").cast(pl.String) == guild_id)
        print(f"Guild {guild_id} selected. Old: {old.height:,}/{old_count:,} rows. "
              f"New: {new.height:,}/{new_count:,} rows.")
    for df in (old, new):
        if df.is_empty() or any(df.select(KEY).null_count().row(0)):
            raise ValueError("Empty export or missing game keys")
    left, right = index(old), index(new)
    changes = differences(old, new)
    start, end = new["EffectiveStartedAt"].min(), new["EffectiveStartedAt"].max()
    print(f"Old only: {len(left.keys()-right.keys()):,} | shared: {len(left.keys()&right.keys()):,} | new only: {len(right.keys()-left.keys()):,}")
    print(f"Shared IDs with differences (excluding JSON): {len(changes):,}")
    audit = {}
    selected = {}
    for mid in sorted(left.keys() | right.keys()):
        a, b = left.get(mid, []), right.get(mid, [])
        t = (b or a)[0]["time"]
        group = ("shared" if a and b else "new_only" if b else
                 "old_missing_time" if t is None else "old_before" if t < start else
                 "old_after" if t > end else "old_inside")
        old_keys = {g["key"] for g in a}
        new_keys = {g["key"] for g in b}
        guilds = {key[0] for key in old_keys | new_keys}
        info = audit[mid] = dict(EffectiveMatchId=mid, DatePerth=day(t), Group=group,
            OldGuildQueues="|".join(sorted(f"{guild}::{queue}" for guild, queue, _ in old_keys)),
            NewGuildQueues="|".join(sorted(f"{guild}::{queue}" for guild, queue, _ in new_keys)),
            OldQueues="|".join(sorted(str(g["key"][1]) for g in a)),
            NewQueues="|".join(sorted(str(g["key"][1]) for g in b)),
            OldErrors="|".join(sorted({e for g in a for e in g["errors"]})),
            NewErrors="|".join(sorted({e for g in b for e in g["errors"]})),
            ChangedFields=changes.get(mid, ""), Source="", Reason="", Conflicts="")
        if len(guilds) > 1:
            info["Reason"] = "ambiguous_guild"
        elif len(old_keys | new_keys) > 1:
            info["Reason"] = "ambiguous_queue"
        elif b and not b[0]["errors"]:
            info["Source"] = "new"
            selected[mid] = b[0]
        elif a and not a[0]["errors"]:
            info["Source"] = "old"
            selected[mid] = a[0]
            if b:
                info["Reason"] = "old_fallback_invalid_new"
        else:
            info["Reason"] = "no_valid_copy"

    # Original IDs also cover discarded wrong-team restarts. Never reintroduce
    # such a fragment as a standalone match from the other snapshot.
    owners = defaultdict(set)
    for mid, g in selected.items():
        for raw in g["ids"]:
            owners[raw].add(mid)
    blocked = defaultdict(set)
    for mids in owners.values():
        if len(mids) < 2:
            continue
        newest = {m for m in mids if audit[m]["Source"] == "new"}
        losers = mids - newest if len(newest) == 1 else mids
        for m in losers:
            blocked[m].update(mids - {m})
    for mid, conflicts in blocked.items():
        audit[mid].update(Source="", Reason="overlapping_fragments", Conflicts="|".join(sorted(conflicts)))
        del selected[mid]

    out.parent.mkdir(parents=True, exist_ok=True)
    report = out.with_name(out.stem + "_audit.csv")
    save(pl.DataFrame(list(audit.values()), infer_schema_length=None).sort("DatePerth","EffectiveMatchId"), report)
    print(f"Audit: {report}")
    print("Group / decision counts:")
    for label, n in sorted(Counter((v["Group"], v["Source"] or v["Reason"]) for v in audit.values()).items()):
        print(f"  {label[0]} / {label[1]}: {n:,}")
    if not selected:
        raise SystemExit("No games survived. No parquet written.")
    parts = []
    for name, df in (("old",old),("new",new)):
        ids = [mid for mid in selected if audit[mid]["Source"] == name]
        if ids:
            parts.append(df.filter(pl.col("EffectiveMatchId").is_in(ids)))
    merged = pl.concat(parts).sort("EffectiveStartedAt","GuildId","QueueNumber","EffectiveGameIndexInSeries",
                                   "EffectiveMatchId","TeamId","XboxXuid")
    if (merged.height != sum(g["n"] for g in selected.values())
            or merged["EffectiveMatchId"].n_unique() != len(selected)
            or sum(len(g["ids"]) for g in selected.values()) != len(set().union(*(g["ids"] for g in selected.values())))):
        raise ValueError("Final count or fragment uniqueness check failed")
    save(merged, out)
    print("Retained matches and player rows by guild:")
    print(merged.group_by("GuildId").agg(
        pl.col("EffectiveMatchId").n_unique().alias("Matches"),
        pl.len().alias("PlayerRows"),
    ).sort("GuildId"))
    times = merged["EffectiveStartedAt"]
    print(f"{day(times.min())} to {day(times.max())} (Perth) | {len(selected):,} games | {merged.height:,} rows")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
