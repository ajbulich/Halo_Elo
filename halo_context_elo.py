"""Context-aware, time-dependent Halo ratings without Bayesian inference.

Inputs match the schema of the supplied `time_dep_bayesian v3(2).ipynb`.
Requires: numpy, pandas, torch and (for parquet) pyarrow or fastparquet.

Typical use:
  python halo_context_elo.py --input bigger_player_games.parquet --aliases account_aliases.csv \
      --output-dir halo_context_results --steps 900
  python halo_context_elo.py --input bigger_player_games.parquet --final-fit --steps 1200

Mathematical model
------------------
1. Trainable player-SERIES latent skills s[p,series] (100 Elo = 1 unit).
   Time smoothing penalises squared changes / elapsed time.
2. Team outcome: Bernoulli(logit = ln(10)/4 * (mean_s_team1 - mean_s_team0)
                              + b_var*(std_s_team1 - std_s_team0)).
3. For each participant, transformed (KPM, APM, DPM, DDPL, AvgLife, ObjectiveShare)
   follows a learned multivariate Gaussian with mode-specific means, common
   full covariance, and learned own/opponent/teammate mean+dispersion effects.
   The effect of skill on every stat is unconstrained in sign.
4. Training jointly minimizes win NLL, telemetry NLL, temporal smoothness and
   parameter shrinkage by deterministic gradient descent (MAP-style).
5. Held-out replay predicts each game BEFORE observing it, then updates all
   players via the gradients of win likelihood and their OWN stat likelihood.
   Other players' ratings are used as DETACHED context during online stat
   updates; the model cannot reward someone for a teammate's stat line.

No manually designed performance score. Winning is not a prerequisite for
rating gains. Losses with excellent (conditional) statistical evidence can
produce a positive change. The frequency is empirical and should be audited.

IMPORTANT: the uploaded notebook includes only code, NOT the parquet/alias
files. This script must be run with the original game parquet to fit results.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F


MODE_ALIASES = {
    "Ranked Slayer": "Slayer", "Slayer": "Slayer", "Oddball": "Oddball",
    "CTF": "Capture the Flag", "Capture the Flag": "Capture the Flag",
    "King of the Hill": "King of the Hill", "Strongholds": "Strongholds",
    "Neutral Bomb": "Neutral Bomb", "Assault:Neutral Bomb": "Neutral Bomb",
    "propper bomb haha": "Neutral Bomb",
}
EXCLUDED_SERIES = {"1238795949266964560::5084"}
FEATURES = ("KPM", "APM", "DPM", "DDPL", "AvgLife", "ObjectiveShare")
STAT_FEATURE_NAMES = ("KillsPerMinute", "AssistsPerMinute", "DamageDealtPerMinute",
                      "AvgDamagePerLife", "AvgLifeSeconds", "ObjectiveShare")
LOG10_OVER4 = math.log(10.0) / 4.0  # ratings use 100 Elo/latent unit


@dataclass
class Config:
    input: str = "bigger_player_games.parquet"
    aliases: str = "account_aliases.csv"
    output_dir: str = "halo_context_results"
    final_fit: bool = False
    train_fraction: float = .80
    seed: int = 42
    steps: int = 900
    lr: float = .035
    outcome_weight: float = 1.5
    telemetry_weight: float = 1.0
    time_weight: float = .12
    prior_weight: float = .008
    coeff_weight: float = .015
    min_participation: float = .10
    online_lr: float = 1.50
    online_outcome_weight: float = 1.0
    online_telemetry_weight: float = .80
    max_update_elo: float = 60.0
    learn_win_variance: bool = False
    device: str = "auto"


def _read_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}. Put it alongside this script or pass --input /path/to/file")
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p, dtype={"XboxXuid": "string"})
    if p.suffix.lower() == ".parquet":
        try:
            return pd.read_parquet(p)
        except ImportError as exc:
            raise ImportError("Parquet support requires `pip install pyarrow` or `pip install fastparquet`.") from exc
    raise ValueError(f"Unsupported input file {p}: use .parquet or .csv")


def _unix_seconds(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_datetime64_any_dtype(series):
        return np.asarray(series.astype("int64") / 1e9, dtype=np.float64)
    vals = pd.to_numeric(series, errors="coerce")
    if vals.notna().mean() > .95:
        a = vals.to_numpy(dtype=np.float64)
        med = np.nanmedian(np.abs(a))
        divider = (1 if med < 1e11 else (1e3 if med < 1e14 else (1e6 if med < 1e17 else 1e9)))
        return a / divider
    dt = pd.to_datetime(series, errors="coerce", utc=True)
    return np.asarray(dt.astype("int64") / 1e9, dtype=np.float64)


def _num(df: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series(default, index=df.index)


def prepare_dataframe(config: Config) -> pd.DataFrame:
    df = _read_table(config.input).copy()
    required = ["XboxXuid", "EffectiveMatchId", "EffectiveStartedAt", "TeamId", "GameWon",
                "ModeName", "ParticipationSeconds", "Kills", "Assists", "DamageDealt",
                "AvgDamagePerLife", "AvgLifeSeconds"]
    if "_SeriesKey" not in df.columns:
        required += ["GuildId", "QueueNumber"]
    missing = [c for c in required if c not in df]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["XboxXuid"] = df["XboxXuid"].astype("string")
    if "GamertagSnapshot" not in df:
        df["GamertagSnapshot"] = df["XboxXuid"]
    if "_SeriesKey" not in df:
        df["_SeriesKey"] = df.GuildId.astype(str) + "::" + df.QueueNumber.astype(str)
    df = df.loc[~df._SeriesKey.isin(EXCLUDED_SERIES)].copy()
    aliases_path = Path(config.aliases)
    if aliases_path.exists():
        aliases = pd.read_csv(aliases_path, dtype="string")
        required_aliases = {"XboxXuid", "CanonicalXboxXuid", "CanonicalGamertag"}
        if not required_aliases.issubset(aliases.columns):
            raise ValueError(f"Alias file requires {sorted(required_aliases)}")
        if aliases.XboxXuid.duplicated().any():
            raise ValueError("Duplicate original XboxXuid in aliases CSV")
        a = aliases.set_index("XboxXuid")
        original = df["XboxXuid"].copy()
        cid = original.map(a["CanonicalXboxXuid"])
        cnm = original.map(a["CanonicalGamertag"])
        df["XboxXuid"] = cid.fillna(original)
        df["GamertagSnapshot"] = cnm.fillna(df["GamertagSnapshot"].astype("string"))
        print(f"Applied {len(a):,} account aliases")
    else:
        print(f"No alias CSV at {aliases_path}; original XUID identities retained")

    df["ModeName"] = df.ModeName.astype(str).map(lambda m: MODE_ALIASES.get(m, m))
    df["TeamId"] = _num(df, "TeamId").fillna(-1).astype(int)
    df = df.loc[df.TeamId.isin([0, 1])].copy()
    df["GameKey"] = df._SeriesKey.astype(str) + "||" + df.EffectiveMatchId.astype(str)
    if df.duplicated(["GameKey", "XboxXuid"]).any():
        examples = df.loc[df.duplicated(["GameKey", "XboxXuid"], keep=False), ["GameKey", "XboxXuid"]].head(8)
        raise ValueError(f"Duplicate canonical participant rows in games:\n{examples}")
    df["StartedSeconds"] = _unix_seconds(df.EffectiveStartedAt)
    if not np.isfinite(df.StartedSeconds.to_numpy()).all():
        raise ValueError("Nonfinite match start timestamps")

    df["ParticipationSeconds"] = _num(df, "ParticipationSeconds")
    df["ParticipationFraction"] = _num(df, "ParticipationFraction", 1.0).fillna(1.0).clip(0, 1)
    for col in ["Kills", "Assists", "DamageDealt", "AvgLifeSeconds", "AvgDamagePerLife", "Deaths", "ObjectiveTimeSeconds"]:
        df[col] = _num(df, col)
    minutes = df["ParticipationSeconds"] / 60
    df["KPM"] = df.Kills / minutes
    df["APM"] = df.Assists / minutes
    df["DPM"] = df.DamageDealt / minutes
    df["AvgLife"] = df.AvgLifeSeconds
    df["DDPL"] = df.AvgDamagePerLife
    df["DamageEfficiency"] = df.DamageDealt / (df.Kills + df.Assists).replace(0, np.nan)
    df["DamageDealtPerLife"] = df.AvgDamagePerLife

    # Objective share is a PROXY based on time on objective; finer mode-specific
    # events (flags, hill captures, bomb actions) can be substituted here.
    objective_total = df.groupby(["GameKey", "TeamId"])["ObjectiveTimeSeconds"].transform("sum")
    df["ObjectiveShare"] = df.ObjectiveTimeSeconds / objective_total.where(objective_total > 0)
    df.loc[df.ModeName.eq("Slayer"), "ObjectiveShare"] = np.nan
    # Do NOT silently treat all-zero objective time as zero participation.
    df.loc[~np.isfinite(df.ObjectiveShare), "ObjectiveShare"] = np.nan
    df["ObjectiveShare"] = df["ObjectiveShare"].clip(0, 1)

    # Eliminate bad/incomplete games, but allow substitution rows. A valid
    # match can contain >8 player rows because someone joined/left.
    valid_keys = []
    for key, grp in df.groupby("GameKey", sort=False):
        if set(grp.TeamId) != {0, 1}:
            continue
        team1 = grp.loc[grp.TeamId.eq(1), "GameWon"]
        team0 = grp.loc[grp.TeamId.eq(0), "GameWon"]
        a, b = _num(grp, "GameWon"), None
        if a.isna().any() or (~a.isin([0, 1])).any():
            continue
        if team1.nunique() != 1 or team0.nunique() != 1 or int(team1.iloc[0]) == int(team0.iloc[0]):
            continue
        if grp.ModeName.nunique() != 1:
            continue
        valid_keys.append(key)
    df = df.loc[df.GameKey.isin(valid_keys)].copy()
    df = df.sort_values(["StartedSeconds", "GameKey", "TeamId", "XboxXuid"]).reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid complete two-team matches")
    print(f"Prepared {len(df):,} participant rows, {df.GameKey.nunique():,} games, "
          f"{df._SeriesKey.nunique():,} series, {df.XboxXuid.nunique():,} players")
    print("Modes:", df.groupby("ModeName").GameKey.nunique().sort_values(ascending=False).to_dict())
    return df


def transform_stats(mat: np.ndarray) -> np.ndarray:
    """All six columns are transformed then standardised via training-only stats."""
    x = np.maximum(mat.copy(), 0.)
    x[:, :5] = np.log1p(x[:, :5])
    x[:, 5] = np.arcsin(np.sqrt(np.clip(x[:, 5], 0, 1)))
    return x


class Data:
    """Tensors for all games. Per-row contexts computed from simultaneous teams."""
    def __init__(self, frame: pd.DataFrame, vocabulary: dict[str, int],
                 modes: dict[str, int], stats_mean: np.ndarray, stats_std: np.ndarray,
                 device: torch.device, state_map: dict | None = None):
        self.frame = frame.reset_index(drop=True)
        self.device = device
        self.vocabulary = vocabulary
        self.modes = modes
        self.keys = list(frame.GameKey.drop_duplicates())
        game_dict = {k: i for i, k in enumerate(self.keys)}
        self.game_idx = torch.as_tensor(frame.GameKey.map(game_dict).to_numpy(), dtype=torch.long, device=device)
        self.game_id = frame.GameKey.to_numpy()
        self.series_key = frame._SeriesKey.to_numpy()
        self.player_xuid = frame.XboxXuid.to_numpy(dtype=str)
        self.display_name = frame.GamertagSnapshot.to_numpy(dtype=str)
        self.started = frame.StartedSeconds.to_numpy(dtype=np.float64)
        self.team = torch.as_tensor(frame.TeamId.to_numpy(dtype=np.int64), device=device)
        self.part = torch.as_tensor(frame.ParticipationFraction.to_numpy(dtype=np.float32), device=device)
        self.player_idx = torch.as_tensor(frame.XboxXuid.map(lambda p: vocabulary.get(str(p), -1)).to_numpy(dtype=np.int64), device=device)
        self.mode_idx = torch.as_tensor(frame.ModeName.map(modes).to_numpy(dtype=np.int64), device=device)
        self.mode_name = frame.ModeName.to_numpy(dtype=str)
        self.num_games = len(self.keys)
        self.num_rows = len(frame)
        self.group_idx = self.game_idx * 2 + self.team
        self.game_mode = torch.zeros(self.num_games, dtype=torch.long, device=device)
        self.outcome = torch.zeros(self.num_games, dtype=torch.float32, device=device)
        self.game_time = np.zeros(self.num_games, dtype=np.float64)
        self.game_series = []
        for i, k in enumerate(self.keys):
            group = frame.loc[frame.GameKey.eq(k)]
            self.game_mode[i] = modes[group.ModeName.iloc[0]]
            self.outcome[i] = float(group.loc[group.TeamId.eq(1), "GameWon"].iloc[0])
            self.game_time[i] = float(group.StartedSeconds.min())
            self.game_series.append(str(group._SeriesKey.iloc[0]))
        raw = frame.loc[:, list(FEATURES)].to_numpy(dtype=np.float64)
        self.raw = raw
        trans = transform_stats(raw)
        mask = np.isfinite(trans[:, :5]).all(axis=1) & (frame.ParticipationFraction.to_numpy() > 0)
        # If objective not available for an objective mode, its 4D core is
        # still usable; the missing objective share is marginalized out.
        self.stats_mask = torch.as_tensor(mask, dtype=torch.bool, device=device)
        self.obj_mask = torch.as_tensor(mask & np.isfinite(trans[:, 5]), dtype=torch.bool, device=device)
        trans = np.where(np.isfinite(trans), trans, stats_mean)
        self.stats = torch.as_tensor((trans - stats_mean) / stats_std, dtype=torch.float32, device=device)
        self.state_idx = None
        if state_map is not None:
            self.state_idx = torch.as_tensor(
                [state_map[(str(p), str(s))] for p, s in zip(self.player_xuid, self.series_key)],
                dtype=torch.long, device=device)


def stats_norm_params(train: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    transformed = transform_stats(train[list(FEATURES)].to_numpy(dtype=np.float64))
    mean = np.nanmean(np.where(np.isfinite(transformed), transformed, np.nan), axis=0)
    std = np.nanstd(np.where(np.isfinite(transformed), transformed, np.nan), axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.)
    std = np.where(np.isfinite(std) & (std > 1e-5), std, 1.)
    return mean.astype(np.float32), std.astype(np.float32)


def dynamic_states(train: pd.DataFrame):
    times = (train.groupby(["XboxXuid", "_SeriesKey"], sort=False).StartedSeconds.min()
             .reset_index().sort_values(["XboxXuid", "StartedSeconds", "_SeriesKey"]))
    records = times.to_dict('records')
    state_map = {(str(r["XboxXuid"]), str(r["_SeriesKey"])): k for k, r in enumerate(records)}
    player_first = []
    prev_idxs, curr_idxs, dts = [], [], []
    last = {}
    for i, r in enumerate(records):
        p = str(r["XboxXuid"])
        if p not in last:
            player_first.append(i)
        else:
            pi, tprev = last[p]
            prev_idxs.append(pi); curr_idxs.append(i)
            dts.append(max((r["StartedSeconds"] - tprev) / 86400, 1 / 24))
        last[p] = (i, r["StartedSeconds"])
    return state_map, np.asarray(player_first), np.asarray(prev_idxs), np.asarray(curr_idxs), np.asarray(dts)


def means_and_stds(r: torch.Tensor, d: Data, detach_context: bool = False):
    """Return means/std in LATENT skill units (100 Elo), with LOO teammates.

    Participant weights are participation fractions. Different games have
    independent team groups. For online evaluation, context ratings are held
    constant when calculating the individual statistical gradient.
    """
    rv = r.detach() if detach_context else r
    n_groups = 2 * d.num_games
    counts = torch.zeros(n_groups, dtype=r.dtype, device=r.device).index_add_(0, d.group_idx, d.part)
    sums = torch.zeros_like(counts).index_add_(0, d.group_idx, rv * d.part)
    sqs = torch.zeros_like(counts).index_add_(0, d.group_idx, rv.square() * d.part)
    mean = sums / counts.clamp_min(1e-6)
    variance = (sqs / counts.clamp_min(1e-6) - mean.square()).clamp_min(0)
    sd = torch.sqrt(variance + 1e-8)
    own_group = d.group_idx
    opp_group = d.game_idx * 2 + (1 - d.team)
    other_n = (counts[own_group] - d.part).clamp_min(1e-6)
    other_mean = (sums[own_group] - d.part * rv) / other_n
    other_var = ((sqs[own_group] - d.part * rv.square()) / other_n - other_mean.square()).clamp_min(0)
    other_sd = torch.sqrt(other_var + 1e-8)
    # Since context is detached here, only the first (self-vs-opponent) term
    # has a gradient w.r.t. the focal player during online rating updates.
    features = torch.stack((r - mean[opp_group], other_mean - mean[opp_group],
                            other_sd, sd[opp_group]), dim=1)
    win_delta = mean[1::2] - mean[::2]
    win_std_delta = sd[1::2] - sd[::2]
    return features, win_delta, win_std_delta


class ContextModel(nn.Module):
    def __init__(self, n_modes: int, data: Data, learn_win_variance: bool = True):
        super().__init__()
        # Pre-fill the mode baselines using training feature averages.
        with torch.no_grad():
            baseline = torch.zeros((n_modes, 6), device=data.device)
            global_mean = torch.zeros(6, device=data.device)
            for k in range(6):
                valid = data.obj_mask if k == 5 else data.stats_mask
                global_mean[k] = data.stats[valid, k].mean() if valid.any() else 0.
            for m in range(n_modes):
                for k in range(6):
                    valid = (data.mode_idx == m) & (data.obj_mask if k == 5 else data.stats_mask)
                    baseline[m, k] = data.stats[valid, k].mean() if valid.any() else global_mean[k]
        self.mode_base = nn.Parameter(baseline.clone())
        self.coeff = nn.Parameter(torch.zeros(4, 6))
        self.interaction = nn.Parameter(torch.zeros(2, 6))
        # Free sign: AvgLife can have a negative skill coefficient.
        # Start with mild expectations; training is free to reverse them.
        with torch.no_grad():
            self.coeff[0, :5] = torch.tensor([.25, .10, .20, .10, 0.0])
        # Trainable covariance with robust positive diagonal.
        self.raw_tril = nn.Parameter(torch.eye(6))
        self.win_var = nn.Parameter(torch.zeros(()), requires_grad=learn_win_variance)

    def predict(self, features: torch.Tensor, mode_idx: torch.Tensor):
        # Extras allow defensive/aggressive interactions with individual gap:
        # [individual gap * teammate advantage, individual gap * opponent sd]
        interactions = torch.stack((features[:, 0] * features[:, 1],
                                    features[:, 0] * features[:, 3]), dim=1)
        return self.mode_base[mode_idx] + features @ self.coeff + interactions @ self.interaction

    def covariance(self):
        lower = torch.tril(self.raw_tril, diagonal=-1)
        diag = F.softplus(torch.diag(self.raw_tril)) + .12
        tril = lower + torch.diag(diag)
        return tril @ tril.T + torch.eye(6, device=tril.device) * .025

    def telemetry_nll(self, pred: torch.Tensor, d: Data):
        """Rowwise robust multivariate Student-t NLL; missing objective marginalized.

        Student-t's shared Mahalanobis distance means interactions/correlations
        are respected, while rare giant stat lines cannot dominate via Gaussian
        quadratic tail penalties. The model remains NON-Bayesian.
        """
        resid = d.stats - pred
        cov = self.covariance()
        loss = torch.zeros((d.num_rows,), device=resid.device, dtype=resid.dtype)
        for dim, valid in ((5, d.stats_mask & ~d.obj_mask), (6, d.obj_mask)):
            if not bool(valid.any()):
                continue
            r = resid[valid, :dim]
            L = torch.linalg.cholesky(cov[:dim, :dim])
            white = torch.linalg.solve_triangular(L, r.T, upper=False).T
            quadratic = white.square().sum(dim=-1)
            log_det = 2.0 * torch.log(torch.diag(L)).sum()
            nu = 6.0  # fixed robust degrees-of-freedom
            loss[valid] = (.5 * (nu + dim) * torch.log1p(quadratic / nu)
                           + .5 * log_det
                           + (.5 * dim * math.log(nu * math.pi)
                              + math.lgamma(nu / 2) - math.lgamma((nu + dim) / 2)))
        return loss

    def win_logits(self, delta_mean: torch.Tensor, delta_std: torch.Tensor):
        return LOG10_OVER4 * delta_mean + self.win_var * delta_std


def build_skill_vector(model_skills: torch.Tensor, data: Data):
    if data.state_idx is None:
        raise ValueError("Training skill states missing")
    return model_skills[data.state_idx]


def losses(model: ContextModel, data: Data, skill: torch.Tensor, cfg: Config,
           first_state: torch.Tensor | None, prev: torch.Tensor | None,
           curr: torch.Tensor | None, dt: torch.Tensor | None):
    r = build_skill_vector(skill, data)
    feats, wd, wsd = means_and_stds(r, data)
    win_logits = model.win_logits(wd, wsd)
    win_nll = F.binary_cross_entropy_with_logits(win_logits, data.outcome)
    pred = model.predict(feats, data.mode_idx)
    row_nll = model.telemetry_nll(pred, data)
    valid = data.stats_mask & (data.part >= cfg.min_participation)
    part = data.part * valid.to(data.part.dtype)
    stats_nll = (row_nll * part).sum() / part.sum().clamp_min(1)
    # Drift smoothing: latent units are 100 Elo; allow larger changes over longer gaps.
    time_penalty = (((skill[curr] - skill[prev]).square()) / ((dt / 7).clamp_min(.25))).mean() if len(curr) else skill.sum() * 0
    base_penalty = skill[first_state].square().mean()
    coeff_penalty = (model.coeff.square().mean() +
                     model.interaction.square().mean() +
                     model.win_var.square())
    loss = (cfg.outcome_weight * win_nll + cfg.telemetry_weight * stats_nll +
            cfg.time_weight * time_penalty + cfg.prior_weight * base_penalty +
            cfg.coeff_weight * coeff_penalty)
    return loss, (win_nll, stats_nll, time_penalty)


def fit_model(train: Data, state_system, cfg: Config, n_modes: int):
    state_map, first, prev, curr, dt = state_system
    device = train.device
    first = torch.as_tensor(first, dtype=torch.long, device=device)
    prev = torch.as_tensor(prev, dtype=torch.long, device=device)
    curr = torch.as_tensor(curr, dtype=torch.long, device=device)
    dt = torch.as_tensor(dt, dtype=torch.float32, device=device)
    model = ContextModel(n_modes, train, cfg.learn_win_variance).to(device)
    s = nn.Parameter(torch.zeros((len(state_map),), device=device))
    optim = torch.optim.Adam([s, *model.parameters()], lr=cfg.lr)
    best = float("inf")
    best_state = None
    for step in range(1, cfg.steps + 1):
        optim.zero_grad(set_to_none=True)
        total, parts = losses(model, train, s, cfg, first, prev, curr, dt)
        if not torch.isfinite(total):
            raise RuntimeError(f"Nonfinite training loss at step {step}")
        total.backward()
        torch.nn.utils.clip_grad_norm_([s, *model.parameters()], 10.)
        optim.step()
        metric = float(total.detach())
        if metric < best:
            best = metric
            best_state = ({k: v.detach().clone() for k, v in model.state_dict().items()}, s.detach().clone())
        if step == 1 or step % max(1, cfg.steps // 10) == 0 or step == cfg.steps:
            print(f"Step {step:4d}/{cfg.steps}: total={metric:.4f}, "
                  f"winNLL={parts[0].item():.4f}, statsNLL={parts[1].item():.4f}, "
                  f"time={parts[2].item():.4f}", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state[0]); s.data.copy_(best_state[1])
    model.eval()
    return model, s.detach()


def calibrate_gradient_scale(model: ContextModel, train: Data, states: torch.Tensor,
                             cfg: Config):
    """Match the TYPICAL magnitudes of score gradients using TRAINING ONLY.

    The coefficient is scale calibration, not a hand-written performance score.
    Default median statistical change is ~0.8x typical outcome change; unusual
    stats can overcome losing. Distributional tail behaviour is learned.
    """
    with torch.enable_grad():
        r = states[train.state_idx].detach().clone().requires_grad_(True)
        features, _, _ = means_and_stds(r, train, detach_context=True)
        pred = model.predict(features, train.mode_idx)
        row_nll = model.telemetry_nll(pred, train)
        active = train.stats_mask & (train.part >= cfg.min_participation)
        sloss = (row_nll * train.part * active.float()).sum()
        gs = torch.autograd.grad(sloss, r, retain_graph=True)[0].detach().abs()
        _, diff, vdiff = means_and_stds(r, train, detach_context=False)
        win_logits = model.win_logits(diff, vdiff)
        wloss = F.binary_cross_entropy_with_logits(win_logits, train.outcome, reduction='sum')
        gw = torch.autograd.grad(wloss, r)[0].detach().abs()
        valid = active & (gs > 1e-8)
        med_stat = float(gs[valid].median()) if bool(valid.any()) else 1.0
        med_win = float(gw[gw > 1e-8].median()) if bool((gw > 1e-8).any()) else .07
        # Small learned sensitivity / badly calibrated scale cannot cause
        # enormous stat updates; retain an auditable fitted scaling coefficient.
        scale = float(np.clip(med_win / max(med_stat, 1e-5), 1e-5, 20.0))
        print(f"Training-only gradient calibration: median|win|={med_win:.4f}; "
              f"median|stats|={med_stat:.4f}; multiplier={scale:.5f}")
        return scale


def current_train_ratings(train: Data, skill: torch.Tensor) -> tuple[dict[str, float], dict[str, str]]:
    frame = train.frame[["XboxXuid", "GamertagSnapshot", "StartedSeconds"]].copy()
    frame["skill"] = skill[train.state_idx].detach().cpu().numpy()
    last = frame.sort_values("StartedSeconds").groupby("XboxXuid", sort=False).tail(1)
    ratings = {str(row.XboxXuid): float(row.skill) for row in last.itertuples(index=False)}
    names = {str(row.XboxXuid): str(row.GamertagSnapshot) for row in last.itertuples(index=False)}
    return ratings, names


def single_game_nll(model: ContextModel, d: Data, ratings: torch.Tensor):
    """Small single-game Data; ratings length equals participant count.

    The win loss gradients reach every roster member, while each participant's
    statistical likelihood gradient reaches ONLY their own rating. Context
    estimates use pregame ratings, and are detached for telemetry updates.
    """
    # Win model uses NON-detached team ratings (full team advantage).
    # Compute full win context afresh so win gradients propagate.
    _, full_wd, full_wsd = means_and_stds(ratings, d, detach_context=False)
    win_logit = model.win_logits(full_wd, full_wsd)
    win_nll = F.binary_cross_entropy_with_logits(win_logit, d.outcome, reduction="sum")
    features, _, _ = means_and_stds(ratings, d, detach_context=True)
    pred = model.predict(features, d.mode_idx)
    row_loss = model.telemetry_nll(pred, d)
    return win_nll, row_loss, torch.sigmoid(win_logit.detach()).item()


def replay_chronological(frame: pd.DataFrame, model: ContextModel,
                         vocabulary: dict[str, int], modes: dict[str, int],
                         stat_mean: np.ndarray, stat_std: np.ndarray,
                         initial: dict[str, float], cfg: Config,
                         gradient_scale: float = 1.0,
                         update: bool = True) -> tuple[pd.DataFrame, dict]:
    """Evaluate strictly pregame and update AFTER each game.

    A player missing from training starts at latent skill=0 (Elo=1500).
    Model coefficients and feature normalisation are fixed at fitted values.
    """
    ratings = dict(initial)
    counts = {p: 50 for p in initial}  # conservative K for established training players
    last_time = {}
    rows = []
    with torch.enable_grad():
        for n, (key, g) in enumerate(frame.groupby("GameKey", sort=False)):
            d = Data(g, vocabulary, modes, stat_mean, stat_std, next(model.parameters()).device)
            # Reordering is Data's frame order; indices below match exactly.
            ps = list(d.player_xuid)
            starting = np.array([ratings.get(p, 0.0) for p in ps], dtype=np.float32)
            rs = torch.tensor(starting, dtype=torch.float32, device=d.device, requires_grad=True)
            win_nll, tele_nll, prob = single_game_nll(model, d, rs)
            gw = torch.autograd.grad(win_nll, rs, retain_graph=True)[0]
            active = d.stats_mask & (d.part >= cfg.min_participation)
            stats_loss = (tele_nll * d.part * active.float()).sum()
            if stats_loss.requires_grad:
                gs = torch.autograd.grad(stats_loss, rs)[0]
            else:
                gs = torch.zeros_like(rs)
            win_grad = gw.detach().cpu().numpy()
            stat_grad = gs.detach().cpu().numpy()
            team = d.team.cpu().numpy()
            actual_win = int(d.outcome.item())
            parts_np = d.part.detach().cpu().numpy()
            grp_stats = {}
            for t in (0, 1):
                ix = (team == t)
                v, w = starting[ix], parts_np[ix]
                mu = float(np.average(v, weights=w)) if w.sum() > 0 else 0.0
                sdv = float(np.sqrt(np.average((v - mu) ** 2, weights=w))) if w.sum() > 0 else 0.0
                grp_stats[t] = (mu, sdv)
            for j, p in enumerate(ps):
                own_probability = prob if team[j] == 1 else 1 - prob
                own_won = actual_win == team[j]
                game_ts = float(d.game_time[0])
                days_away = max(0, (game_ts - last_time[p]) / 86400) if p in last_time else 0
                # Inactivity increases responsiveness modestly, WITHOUT a rating decay.
                inactivity = 1 + min(.35, .10 * math.log1p(days_away / 14))
                experience = .70 + .30 * math.exp(-counts.get(p, 0) / 50)
                rate = cfg.online_lr * inactivity * experience
                dw = -100 * rate * cfg.online_outcome_weight * float(win_grad[j])
                ds = -100 * rate * cfg.online_telemetry_weight * gradient_scale * float(stat_grad[j])
                delta = float(np.clip(dw + ds, -cfg.max_update_elo, cfg.max_update_elo)) if update else 0.0
                # Stored rating is in 100-Elo latent units; delta is Elo points.
                new_rating = float(ratings.get(p, 0.) + delta / 100.0)
                other = (team == team[j]) & (np.arange(len(ps)) != j)
                if other.any() and parts_np[other].sum() > 0:
                    tm = float(np.average(starting[other], weights=parts_np[other]))
                    ts = float(np.sqrt(np.average((starting[other] - tm) ** 2,
                                                  weights=parts_np[other])))
                else:
                    tm, ts = 0.0, 0.0
                rows.append({
                    "GameKey": key, "SeriesKey": str(d.game_series[0]),
                    "StartedSeconds": game_ts, "XboxXuid": p, "Gamertag": str(d.display_name[j]),
                    "ModeName": str(d.mode_name[j]), "TeamId": int(team[j]),
                    "TeammateMeanElo": 1500 + 100 * tm,
                    "TeammateStdElo": 100 * ts,
                    "OpponentMeanElo": 1500 + 100 * grp_stats[1 - team[j]][0],
                    "OpponentStdElo": 100 * grp_stats[1 - team[j]][1],
                    "FullTeamMeanElo": 1500 + 100 * grp_stats[team[j]][0],
                    "FullTeamStdElo": 100 * grp_stats[team[j]][1],
                    "Won": int(own_won), "PregameWinProb": own_probability,
                    "PregameElo": round(1500 + 100 * float(starting[j]), 4),
                    "OutcomeDelta": dw, "StatisticalDelta": ds, "EloDelta": delta,
                    "PostgameElo": round(1500 + 100 * new_rating, 4),
                    "KPM": float(d.raw[j, 0]), "APM": float(d.raw[j, 1]),
                    "DPM": float(d.raw[j, 2]), "DamageDealtPerLife": float(d.raw[j, 3]),
                    "AvgLife": float(d.raw[j, 4]), "ObjectiveShare": float(d.raw[j, 5]),
                    "DamageEfficiency": float(d.frame.DamageEfficiency.iloc[j]),
                })
                ratings[p] = new_rating
                counts[p] = counts.get(p, 0) + 1
                last_time[p] = game_ts
            if (n + 1) % 2000 == 0:
                print(f"Replayed {n+1:,}/{frame.GameKey.nunique():,} games", flush=True)
    result = pd.DataFrame(rows)
    return result, ratings


def summarize_and_save(df: pd.DataFrame, ratings: dict, names: dict,
                       path: Path, title: str):
    if df.empty:
        return
    df.to_csv(path / f"{title}_game_updates.csv", index=False)
    game_level = df.drop_duplicates("GameKey")
    team1 = df.loc[df.TeamId == 1].drop_duplicates("GameKey")
    outcome = team1.Won.to_numpy(dtype=float)
    p = team1.PregameWinProb.to_numpy(dtype=float)
    eps = 1e-7
    brier = float(np.mean((p - outcome) ** 2))
    logloss = float(-np.mean(outcome * np.log(np.clip(p, eps, 1 - eps)) +
                             (1 - outcome) * np.log(np.clip(1 - p, eps, 1 - eps))))
    eligible_losses = df[df.Won.eq(0)]
    win_rate = float((df.loc[df.Won.eq(1), "EloDelta"] > 0).mean())
    positive_loss = float((eligible_losses.EloDelta > 0).mean()) if len(eligible_losses) else float("nan")
    # Statistical 'good' means the model's OWN-stat evidence favors higher skill.
    good_loss = eligible_losses.loc[eligible_losses.StatisticalDelta > 0]
    good_gain = float((good_loss.EloDelta > 0).mean()) if len(good_loss) else float("nan")
    print(f"\n{title} | {len(game_level):,} games | Brier={brier:.4f} "
          f"| logloss={logloss:.4f}")
    print(f"  Players gaining Elo after a loss: {100 * positive_loss:.1f}%")
    print(f"  Losses with positive statistical evidence that gain Elo: {100 * good_gain:.1f}%")
    print(f"  Players gaining Elo after a win: {100 * win_rate:.1f}%")
    leaders = pd.DataFrame([{"XboxXuid": p, "Gamertag": names.get(p, p),
                             "Elo": round(1500 + 100 * s, 2)} for p, s in ratings.items()])
    appearances = df.groupby("XboxXuid").size().rename("ReplayedGames")
    leaders = leaders.merge(appearances, left_on="XboxXuid", right_index=True, how="left")
    leaders.ReplayedGames = leaders.ReplayedGames.fillna(0).astype(int)
    leaders.sort_values("Elo", ascending=False).to_csv(path / f"{title}_leaderboard.csv", index=False)
    with open(path / f"{title}_metrics.json", "w") as f:
        json.dump({"n_games": len(game_level), "brier": brier, "logloss": logloss,
                   "fraction_loss_gain": positive_loss, "fraction_positive_stats_loss_gain": good_gain,
                   "fraction_win_gain": win_rate}, f, indent=2)
    print(leaders.sort_values("Elo", ascending=False).head(12).to_string(index=False))


def run(cfg: Config):
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device)
    path = Path(cfg.output_dir); path.mkdir(parents=True, exist_ok=True)
    df = prepare_dataframe(cfg)
    series_ranges = (df.groupby("_SeriesKey").StartedSeconds.agg(["min", "max"])
                     .sort_values("min"))
    series_order = series_ranges.index.tolist()
    if cfg.final_fit:
        fit_keys, val_keys = series_order, []
    else:
        cut = min(len(series_order) - 1, max(1, int(len(series_order) * cfg.train_fraction)))
        split_time = float(series_ranges.iloc[cut]["min"])
        # Avoid chronological leakage from overlapping series. A series that
        # crosses the boundary is omitted from BOTH train and validation.
        fit_keys = series_ranges.index[series_ranges["max"] < split_time].tolist()
        val_keys = series_ranges.index[series_ranges["min"] >= split_time].tolist()
        omitted = len(series_order) - len(fit_keys) - len(val_keys)
        if omitted:
            print(f"Excluded {omitted} boundary-crossing series from evaluation")
        if not fit_keys:
            raise ValueError("No complete series strictly before validation boundary")
    train = df.loc[df._SeriesKey.isin(fit_keys)].copy()
    validation = df.loc[df._SeriesKey.isin(val_keys)].copy()
    print(f"Fitting {len(fit_keys):,} series; held out {len(val_keys):,} later series")
    players = sorted(train.XboxXuid.astype(str).unique().tolist())
    modes = sorted(df.ModeName.unique().tolist())
    voc = {p: i for i, p in enumerate(players)}
    mode_to_idx = {m: i for i, m in enumerate(modes)}
    mean, sd = stats_norm_params(train)
    state_sys = dynamic_states(train)
    train_data = Data(train, voc, mode_to_idx, mean, sd, device, state_sys[0])
    model, states = fit_model(train_data, state_sys, cfg, len(modes))
    train_ratings, names = current_train_ratings(train_data, states)
    gradient_scale = calibrate_gradient_scale(model, train_data, states, cfg)
    # Save learned data for reusable online predictions & diagnostics.
    # Offline fitted series history is a SMOOTHED in-sample trajectory: do not
    # confuse it with a prospective sequence of updates.
    name_map = dict(zip(train.XboxXuid.astype(str), train.GamertagSnapshot.astype(str)))
    per_series_times = (train.groupby(["XboxXuid", "_SeriesKey"]).StartedSeconds.min().to_dict())
    series_hist = []
    for (p, sr), si in state_sys[0].items():
        series_hist.append({"XboxXuid": p, "Gamertag": name_map.get(p, p),
                            "SeriesKey": sr,
                            "SeriesStartedSeconds": float(per_series_times[(p, sr)]),
                            "FittedElo": 1500 + 100 * float(states[si].cpu())})
    pd.DataFrame(series_hist).sort_values(["XboxXuid", "SeriesStartedSeconds"]).to_csv(
        path / "fitted_series_skill_history.csv", index=False)
    checkpoint = {
        "model": {k: v.cpu() for k, v in model.state_dict().items()},
        "mode_names": modes, "player_vocab": players,
        "stats_mean": mean, "stats_std": sd,
        "ratings_latent": train_ratings, "player_names": names,
        "online_gradient_scale": gradient_scale,
        "config": vars(cfg),
    }
    torch.save(checkpoint, path / "model.pt")
    coeff = pd.DataFrame(model.coeff.detach().cpu().numpy(),
                         index=["SelfMinusOpp", "OtherTeammatesMinusOpp", "TeammateSD", "OpponentSD"],
                         columns=FEATURES)
    coeff.to_csv(path / "learned_context_coefficients.csv")
    intercept = pd.DataFrame(model.mode_base.detach().cpu().numpy(), index=modes, columns=FEATURES)
    intercept.to_csv(path / "mode_baselines_standardized.csv")
    pd.DataFrame(model.covariance().detach().cpu().numpy(), index=FEATURES, columns=FEATURES).to_csv(path / "residual_covariance.csv")
    print("\nContext coefficients (on standardised, transformed metric scale per +100 rating points):")
    print(coeff.round(3).to_string())
    print("Win team-SD coefficient (latent units):", float(model.win_var.detach().cpu()))

    if not cfg.final_fit and len(validation):
        for r in validation.itertuples(index=False):
            names[str(r.XboxXuid)] = str(r.GamertagSnapshot)
        replay, new_ratings = replay_chronological(validation, model, voc, mode_to_idx,
                                                    mean, sd, train_ratings, cfg,
                                                    gradient_scale=gradient_scale)
        summarize_and_save(replay, new_ratings, names, path, "validation")
    else:
        # Full-fit leaderboard is estimated on the entire dataset. Do NOT
        # present this as a leakage-free prospective evaluation.
        result = pd.DataFrame([{"XboxXuid": p, "Gamertag": names.get(p, p),
                                "Elo": round(1500 + 100 * s, 2),
                                "Games": int((train.XboxXuid == p).sum())}
                               for p, s in train_ratings.items()])
        result.sort_values("Elo", ascending=False).to_csv(path / "production_leaderboard.csv", index=False)
        print("\nProduction (in-sample) leaderboard:")
        print(result.sort_values("Elo", ascending=False).head(20).to_string(index=False))
    print(f"\nSaved results in {path.resolve()}")
    return model, states


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for field, typ in [("input", str), ("aliases", str), ("output_dir", str),
                       ("train_fraction", float), ("seed", int), ("steps", int),
                       ("lr", float), ("outcome_weight", float),
                       ("telemetry_weight", float), ("time_weight", float),
                       ("prior_weight", float), ("coeff_weight", float),
                       ("min_participation", float), ("online_lr", float),
                       ("online_outcome_weight", float), ("online_telemetry_weight", float),
                       ("max_update_elo", float), ("device", str)]:
        p.add_argument("--" + field.replace("_", "-"), type=typ, default=getattr(Config, field))
    p.add_argument("--final-fit", action="store_true")
    p.add_argument("--learn-win-variance", action="store_true")
    args = p.parse_args()
    kwargs = vars(args)
    kwargs["learn_win_variance"] = kwargs.pop("learn_win_variance")
    run(Config(**kwargs))


if __name__ == "__main__":
    main()
