from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import polars as pl

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader


# ================================================================
# CONFIG
# ================================================================

PARQUET_PATH = Path("player_games.parquet")

STYLE_DIM = 6

TELEMETRY_COLS = [
    "KillsPerMinute",
    "DeathsPerMinute",
    "AssistsPerMinute",
    "DamageDealtPerMinute",
    "AvgDamagePerLife",
    "AvgLifeSeconds",
]

TRAIN_FRACTION = 0.80

BATCH_SIZE = 128
LR = 2e-3
WEIGHT_DECAY = 1e-4

MAX_EPOCHS = 200
PATIENCE = 25

# The primary job is predicting competitive outcomes.
# Telemetry is deliberately secondary.
LAMBDA_TELEMETRY = 0.15

# Encourage style not to simply become another skill score.
LAMBDA_DECORRELATION = 0.01

# Strongly discourage huge chemistry effects.
LAMBDA_CHEMISTRY_REG = 0.01

LAMBDA_STRENGTH_MEAN = 0.001

GRAD_CLIP = 5.0

SEED = 42


torch.manual_seed(SEED)
np.random.seed(SEED)


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ================================================================
# 1. LOAD CANONICAL EFFECTIVE PLAYER-GAME DATA
# ================================================================

df = pl.read_parquet(PARQUET_PATH)

required_columns = [
    "GuildId",
    "QueueNumber",
    "EffectiveMatchId",
    "EffectiveStartedAt",

    "XboxXuid",
    "GamertagSnapshot",

    "TeamId",
    "GameWon",
    "ModeName",

    "ParticipationFraction",

    # Used so chemistry doesn't get incorrectly assigned between
    # an outgoing player and their replacement.
    "PlayerFirstFragmentIndex",
    "PlayerLastFragmentIndex",

    *TELEMETRY_COLS,
]


missing = [
    c for c in required_columns
    if c not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )


# Standard 2-team games only.
df = df.filter(
    pl.col("TeamId").is_in([0, 1])
)


# Give every series a unique key.
df = df.with_columns(
    pl.concat_str(
        [
            pl.col("GuildId"),
            pl.lit("::"),
            pl.col("QueueNumber").cast(pl.String),
        ]
    ).alias("_SeriesKey")
)


# ================================================================
# 2. CHRONOLOGICAL TRAIN / VALIDATION SPLIT BY SERIES
# ================================================================
#
# Never randomly split individual games.
#
# Otherwise:
#
#   Games 1-3 of Series 100 -> train
#   Games 4-5 of Series 100 -> validation
#
# would be an obvious leakage problem.
# ================================================================

series_order = (
    df
    .group_by("_SeriesKey")
    .agg(
        pl.col("EffectiveStartedAt")
        .min()
        .alias("SeriesStartedAt")
    )
    .sort("SeriesStartedAt")
)


n_train_series = int(
    series_order.height * TRAIN_FRACTION
)

n_train_series = max(
    1,
    min(
        n_train_series,
        series_order.height - 1,
    )
)


train_series_keys = (
    series_order
    .head(n_train_series)
    ["_SeriesKey"]
    .to_list()
)

val_series_keys = (
    series_order
    .slice(n_train_series)
    ["_SeriesKey"]
    .to_list()
)


train_df = df.filter(
    pl.col("_SeriesKey")
    .is_in(train_series_keys)
)

val_df = df.filter(
    pl.col("_SeriesKey")
    .is_in(val_series_keys)
)


print(
    f"Train series: {len(train_series_keys):,}"
)

print(
    f"Val series:   {len(val_series_keys):,}"
)


# ================================================================
# 3. CREATE PLAYER / MODE VOCABULARIES
# ================================================================
#
# Index 0 = unknown.
#
# Importantly, the vocabulary is made from TRAINING DATA ONLY.
# A genuinely unseen validation player therefore gets the
# unknown embedding rather than leaking their future identity.
# ================================================================

training_players = sorted(
    train_df["XboxXuid"]
    .unique()
    .to_list()
)

player_to_idx = {
    xuid: i + 1
    for i, xuid in enumerate(training_players)
}


training_modes = sorted(
    train_df["ModeName"]
    .unique()
    .to_list()
)

mode_to_idx = {
    mode: i + 1
    for i, mode in enumerate(training_modes)
}


print(
    f"Known training players: {len(player_to_idx):,}"
)

print(
    f"Known modes:            {len(mode_to_idx):,}"
)


# ================================================================
# 4. STANDARDISE TELEMETRY USING TRAINING DATA ONLY
# ================================================================

train_telemetry = (
    train_df
    .select(
        [
            pl.col(c)
            .cast(pl.Float64)
            .fill_null(float("nan"))
            for c in TELEMETRY_COLS
        ]
    )
    .to_numpy()
    .astype(np.float32)
)


telemetry_mean = np.nanmean(
    train_telemetry,
    axis=0,
)

telemetry_std = np.nanstd(
    train_telemetry,
    axis=0,
)


# Avoid divide-by-zero.
telemetry_std = np.where(
    telemetry_std < 1e-6,
    1.0,
    telemetry_std,
)


print("\nTelemetry normalisation:")

for name, mean, std in zip(
    TELEMETRY_COLS,
    telemetry_mean,
    telemetry_std,
):
    print(
        f"{name:25s} mean={mean:8.3f} "
        f"std={std:8.3f}"
    )


# ================================================================
# 5. GIVE EACH SERIES TOTAL TRAINING WEIGHT = 1
# ================================================================
#
# A 5-game series:
#
#      each game weight = 1/5
#
# A 3-game series:
#
#      each game weight = 1/3
#
# This means we're still learning from individual game outcomes,
# but long series aren't treated as many independent matchmaking
# experiments.
# ================================================================

series_counts_df = (
    df
    .group_by("_SeriesKey")
    .agg(
        pl.col("EffectiveMatchId")
        .n_unique()
        .alias("NumGames")
    )
)


series_game_counts = {
    key: int(n)
    for key, n in series_counts_df.iter_rows()
}


# ================================================================
# 6. DATASET
# ================================================================

class HaloMatchDataset(Dataset):

    def __init__(
        self,
        frame: pl.DataFrame,
        player_to_idx: dict,
        mode_to_idx: dict,
        telemetry_mean: np.ndarray,
        telemetry_std: np.ndarray,
        series_game_counts: dict,
    ):

        self.samples = []

        groups = frame.partition_by(
            [
                "_SeriesKey",
                "EffectiveMatchId",
            ],
            maintain_order=True,
        )

        for game in groups:

            teams = set(
                game["TeamId"].to_list()
            )

            # Require both teams.
            if teams != {0, 1}:
                continue

            series_key = game["_SeriesKey"][0]

            mode_name = game["ModeName"][0]

            mode_idx = mode_to_idx.get(
                mode_name,
                0,
            )


            # ----------------------------------------------------
            # Player identities
            # ----------------------------------------------------

            player_idx = np.asarray(
                [
                    player_to_idx.get(xuid, 0)
                    for xuid in game["XboxXuid"]
                ],
                dtype=np.int64,
            )

            team_id = np.asarray(
                game["TeamId"].to_list(),
                dtype=np.int64,
            )


            # ----------------------------------------------------
            # Participation weights
            # ----------------------------------------------------

            participation = np.asarray(
                game["ParticipationFraction"]
                .fill_null(1.0)
                .to_list(),
                dtype=np.float32,
            )

            participation = np.clip(
                participation,
                0.0,
                1.0,
            )


            # ----------------------------------------------------
            # Restart-fragment ranges
            #
            # These let chemistry distinguish:
            #
            #   A + outgoing substitute
            #
            # from
            #
            #   outgoing + incoming replacement
            #
            # who never actually played together.
            # ----------------------------------------------------

            first_fragment = np.asarray(
                game["PlayerFirstFragmentIndex"]
                .to_list(),
                dtype=np.int64,
            )

            last_fragment = np.asarray(
                game["PlayerLastFragmentIndex"]
                .to_list(),
                dtype=np.int64,
            )


            # ----------------------------------------------------
            # Outcome
            #
            # Define target = 1 if Team 1 won.
            # ----------------------------------------------------

            team1 = game.filter(
                pl.col("TeamId") == 1
            )

            game_won_team1 = float(
                team1["GameWon"].max()
            )


            # ----------------------------------------------------
            # Telemetry target
            # ----------------------------------------------------

            telemetry = (
                game
                .select(
                    [
                        pl.col(c)
                        .cast(pl.Float64)
                        .fill_null(float("nan"))
                        for c in TELEMETRY_COLS
                    ]
                )
                .to_numpy()
                .astype(np.float32)
            )


            telemetry_mask = np.isfinite(
                telemetry
            )


            telemetry_standardised = (
                telemetry - telemetry_mean
            ) / telemetry_std


            # Missing values don't contribute to loss.
            telemetry_standardised[
                ~telemetry_mask
            ] = 0.0


            # ----------------------------------------------------
            # Every series has total weight ~1.
            # ----------------------------------------------------

            series_weight = (
                1.0
                / series_game_counts[series_key]
            )


            self.samples.append(
                {
                    "player_idx": player_idx,
                    "team_id": team_id,
                    "participation": participation,

                    "first_fragment": first_fragment,
                    "last_fragment": last_fragment,

                    "mode_idx": mode_idx,

                    "win_target": game_won_team1,

                    "telemetry": telemetry_standardised,
                    "telemetry_mask": telemetry_mask,

                    "series_weight": series_weight,
                }
            )


    def __len__(self):
        return len(self.samples)


    def __getitem__(self, index):
        return self.samples[index]


# Current Polars supports partitioning a dataframe directly into
# grouped sub-dataframes, which is what the dataset above uses.
# https://docs.pola.rs/.../partition_by


# ================================================================
# 7. COLLATE VARIABLE-SIZED TEAMS
# ================================================================
#
# Effective matches may contain >8 rows due to substitutions.
#
# Rather than padding teams to a fixed number of players, just
# concatenate all player rows and store which match they belong to.
# ================================================================

def collate_matches(samples):

    player_idx = []
    team_id = []
    participation = []

    first_fragment = []
    last_fragment = []

    match_idx = []
    mode_idx = []

    telemetry = []
    telemetry_mask = []

    win_target = []
    series_weight = []


    for m, sample in enumerate(samples):

        n = len(
            sample["player_idx"]
        )

        player_idx.append(
            sample["player_idx"]
        )

        team_id.append(
            sample["team_id"]
        )

        participation.append(
            sample["participation"]
        )

        first_fragment.append(
            sample["first_fragment"]
        )

        last_fragment.append(
            sample["last_fragment"]
        )

        match_idx.append(
            np.full(
                n,
                m,
                dtype=np.int64,
            )
        )

        mode_idx.append(
            np.full(
                n,
                sample["mode_idx"],
                dtype=np.int64,
            )
        )

        telemetry.append(
            sample["telemetry"]
        )

        telemetry_mask.append(
            sample["telemetry_mask"]
        )

        win_target.append(
            sample["win_target"]
        )

        series_weight.append(
            sample["series_weight"]
        )


    return {

        "player_idx": torch.tensor(
            np.concatenate(player_idx),
            dtype=torch.long,
        ),

        "team_id": torch.tensor(
            np.concatenate(team_id),
            dtype=torch.long,
        ),

        "participation": torch.tensor(
            np.concatenate(participation),
            dtype=torch.float32,
        ),

        "first_fragment": torch.tensor(
            np.concatenate(first_fragment),
            dtype=torch.long,
        ),

        "last_fragment": torch.tensor(
            np.concatenate(last_fragment),
            dtype=torch.long,
        ),

        "match_idx": torch.tensor(
            np.concatenate(match_idx),
            dtype=torch.long,
        ),

        "mode_idx": torch.tensor(
            np.concatenate(mode_idx),
            dtype=torch.long,
        ),

        "telemetry": torch.tensor(
            np.concatenate(telemetry),
            dtype=torch.float32,
        ),

        "telemetry_mask": torch.tensor(
            np.concatenate(telemetry_mask),
            dtype=torch.bool,
        ),

        "win_target": torch.tensor(
            win_target,
            dtype=torch.float32,
        ),

        "series_weight": torch.tensor(
            series_weight,
            dtype=torch.float32,
        ),
    }


train_dataset = HaloMatchDataset(
    train_df,
    player_to_idx,
    mode_to_idx,
    telemetry_mean,
    telemetry_std,
    series_game_counts,
)

val_dataset = HaloMatchDataset(
    val_df,
    player_to_idx,
    mode_to_idx,
    telemetry_mean,
    telemetry_std,
    series_game_counts,
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_matches,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_matches,
)


print(
    f"\nTraining effective games: "
    f"{len(train_dataset):,}"
)

print(
    f"Validation effective games: "
    f"{len(val_dataset):,}"
)


# ================================================================
# 8. SEGMENT SUM
# ================================================================

def segment_sum(
    x: torch.Tensor,
    index: torch.Tensor,
    n_segments: int,
):

    output_shape = (
        n_segments,
        *x.shape[1:],
    )

    out = x.new_zeros(
        output_shape
    )

    out.index_add_(
        0,
        index,
        x,
    )

    return out


# ================================================================
# 9. MODEL
# ================================================================

class HaloStyleStrengthModel(nn.Module):

    def __init__(
        self,
        num_players: int,
        num_modes: int,
        style_dim: int,
        num_telemetry: int,
    ):

        super().__init__()

        self.style_dim = style_dim


        # --------------------------------------------------------
        # Explicit scalar general strength
        # --------------------------------------------------------

        self.strength = nn.Embedding(
            num_players + 1,
            1,
            padding_idx=0,
        )


        # --------------------------------------------------------
        # Player playstyle embedding
        # --------------------------------------------------------

        self.style = nn.Embedding(
            num_players + 1,
            style_dim,
            padding_idx=0,
        )


        # --------------------------------------------------------
        # Mode embedding
        #
        # This allows player STYLE to have different suitability
        # for CTF / Slayer / Oddball etc.
        #
        # Chemistry itself remains global.
        # --------------------------------------------------------

        self.mode = nn.Embedding(
            num_modes + 1,
            style_dim,
            padding_idx=0,
        )


        # --------------------------------------------------------
        # One GLOBAL chemistry matrix
        #
        # z_i^T W z_j
        #
        # No mode-specific chemistry yet.
        # --------------------------------------------------------

        self.chemistry_matrix = nn.Parameter(
            torch.randn(
                style_dim,
                style_dim,
            ) * 0.02
        )


        # Start mode/chemistry effects small.
        self.raw_mode_scale = nn.Parameter(
            torch.tensor(-2.0)
        )

        self.raw_chemistry_scale = nn.Parameter(
            torch.tensor(-3.0)
        )


        # --------------------------------------------------------
        # Telemetry prediction head
        #
        # Inputs:
        #
        #   own strength
        #   own style
        #   teammate style
        #   opponent style
        #   teammate average strength
        #   opponent average strength
        #   mode
        # --------------------------------------------------------

        telemetry_input_dim = (
            4 * style_dim
            + 3
        )


        self.telemetry_head = nn.Sequential(

            nn.Linear(
                telemetry_input_dim,
                32,
            ),

            nn.GELU(),

            nn.Linear(
                32,
                32,
            ),

            nn.GELU(),

            nn.Linear(
                32,
                num_telemetry,
            ),
        )


        self.reset_parameters()


    def reset_parameters(self):

        nn.init.zeros_(
            self.strength.weight
        )

        nn.init.normal_(
            self.style.weight,
            mean=0.0,
            std=0.1,
        )

        nn.init.normal_(
            self.mode.weight,
            mean=0.0,
            std=0.1,
        )


        # Unknown embeddings stay zero.
        with torch.no_grad():

            self.strength.weight[0].zero_()
            self.style.weight[0].zero_()
            self.mode.weight[0].zero_()


    def get_style(
        self,
        player_idx,
    ):

        raw = self.style(
            player_idx
        )

        # --------------------------------------------------------
        # Fix style-vector magnitude.
        #
        # This makes it much harder for:
        #
        #     ||z_i||
        #
        # to quietly become another skill rating.
        # --------------------------------------------------------

        z = F.normalize(
            raw,
            dim=-1,
            eps=1e-6,
        )

        # Preserve unknown vector as exactly zero.
        unknown = (
            player_idx == 0
        ).unsqueeze(-1)

        z = torch.where(
            unknown,
            torch.zeros_like(z),
            z,
        )

        return z


    def get_mode(
        self,
        mode_idx,
    ):

        raw = self.mode(
            mode_idx
        )

        m = F.normalize(
            raw,
            dim=-1,
            eps=1e-6,
        )

        unknown = (
            mode_idx == 0
        ).unsqueeze(-1)

        return torch.where(
            unknown,
            torch.zeros_like(m),
            m,
        )


    def calculate_chemistry(
        self,
        z,
        participation,
        group_idx,
        first_fragment,
        last_fragment,
        n_groups,
    ):

        # Symmetric chemistry:
        #
        # chemistry(i,j) == chemistry(j,i)

        W = 0.5 * (
            self.chemistry_matrix
            + self.chemistry_matrix.T
        )


        result = z.new_zeros(
            n_groups
        )


        # Teams are tiny, so a simple pair loop is completely fine
        # and lets us correctly handle substitute overlap.

        for group in range(n_groups):

            idx = torch.where(
                group_idx == group
            )[0]

            if idx.numel() < 2:
                continue


            pairs = torch.combinations(
                idx,
                r=2,
            )


            a = pairs[:, 0]
            b = pairs[:, 1]


            # ----------------------------------------------------
            # Were they actually present in at least one common
            # restart fragment?
            #
            # This prevents:
            #
            # outgoing substitute D
            # incoming substitute E
            #
            # from receiving chemistry despite never playing
            # together.
            # ----------------------------------------------------

            overlap = (
                torch.maximum(
                    first_fragment[a],
                    first_fragment[b],
                )
                <=
                torch.minimum(
                    last_fragment[a],
                    last_fragment[b],
                )
            ).float()


            # A full player + 30% substitute gets ~30% chemistry.
            pair_exposure = torch.minimum(
                participation[a],
                participation[b],
            )


            pair_score = torch.einsum(
                "bi,ij,bj->b",
                z[a],
                W,
                z[b],
            )


            result[group] = (
                overlap
                * pair_exposure
                * pair_score
            ).sum() / math.sqrt(
                self.style_dim
            )


        return result


    def forward(
        self,
        batch,
    ):

        player_idx = batch[
            "player_idx"
        ]

        team_id = batch[
            "team_id"
        ]

        match_idx = batch[
            "match_idx"
        ]

        participation = batch[
            "participation"
        ]

        first_fragment = batch[
            "first_fragment"
        ]

        last_fragment = batch[
            "last_fragment"
        ]

        mode_idx = batch[
            "mode_idx"
        ]


        num_matches = (
            batch["win_target"].shape[0]
        )

        num_groups = (
            num_matches * 2
        )


        # Team grouping:
        #
        # match 0 team 0 -> group 0
        # match 0 team 1 -> group 1
        # match 1 team 0 -> group 2
        # match 1 team 1 -> group 3
        #
        group_idx = (
            match_idx * 2
            + team_id
        )


        # --------------------------------------------------------
        # PLAYER LATENTS
        # --------------------------------------------------------

        strength = (
            self.strength(
                player_idx
            )
            .squeeze(-1)
        )

        z = self.get_style(
            player_idx
        )

        mode_z = self.get_mode(
            mode_idx
        )


        # --------------------------------------------------------
        # PLAYER-MODE FIT
        # --------------------------------------------------------

        mode_scale = F.softplus(
            self.raw_mode_scale
        )

        mode_fit = (
            z * mode_z
        ).sum(
            dim=-1
        ) / math.sqrt(
            self.style_dim
        )


        effective_player_strength = (
            strength
            + mode_scale * mode_fit
        )


        # --------------------------------------------------------
        # SUM PLAYER STRENGTH INTO TEAM STRENGTH
        # --------------------------------------------------------

        team_strength = segment_sum(

            participation
            * effective_player_strength,

            group_idx,

            num_groups,
        )


        # --------------------------------------------------------
        # GLOBAL TEAM CHEMISTRY
        # --------------------------------------------------------

        chemistry = self.calculate_chemistry(

            z=z,

            participation=participation,

            group_idx=group_idx,

            first_fragment=first_fragment,

            last_fragment=last_fragment,

            n_groups=num_groups,
        )


        chemistry_scale = F.softplus(
            self.raw_chemistry_scale
        )


        team_score = (
            team_strength
            + chemistry_scale
            * chemistry
        )


        team_score = team_score.view(
            num_matches,
            2,
        )


        # Positive means Team 1 stronger.
        win_logit = (
            team_score[:, 1]
            - team_score[:, 0]
        )


        # ========================================================
        # TELEMETRY CONTEXT
        # ========================================================

        # Team exposure
        team_weight = segment_sum(
            participation,
            group_idx,
            num_groups,
        )


        # Weighted team style
        team_style_sum = segment_sum(

            participation.unsqueeze(-1)
            * z,

            group_idx,

            num_groups,
        )


        # Weighted team scalar strength
        team_scalar_strength_sum = segment_sum(

            participation
            * strength,

            group_idx,

            num_groups,
        )


        # --------------------------------------------------------
        # TEAMMATES, EXCLUDING SELF
        # --------------------------------------------------------

        own_group = group_idx


        teammate_weight = (
            team_weight[own_group]
            - participation
        )


        teammate_style_sum = (
            team_style_sum[own_group]
            - participation.unsqueeze(-1)
            * z
        )


        teammate_strength_sum = (
            team_scalar_strength_sum[
                own_group
            ]
            - participation
            * strength
        )


        teammate_style = (
            teammate_style_sum
            / teammate_weight
            .clamp_min(1e-6)
            .unsqueeze(-1)
        )


        teammate_strength = (
            teammate_strength_sum
            / teammate_weight
            .clamp_min(1e-6)
        )


        # --------------------------------------------------------
        # OPPONENT TEAM
        # --------------------------------------------------------

        opponent_group = (
            match_idx * 2
            + (1 - team_id)
        )


        opponent_style = (
            team_style_sum[
                opponent_group
            ]
            /
            team_weight[
                opponent_group
            ]
            .clamp_min(1e-6)
            .unsqueeze(-1)
        )


        opponent_strength = (
            team_scalar_strength_sum[
                opponent_group
            ]
            /
            team_weight[
                opponent_group
            ]
            .clamp_min(1e-6)
        )


        # --------------------------------------------------------
        # TELEMETRY HEAD
        # --------------------------------------------------------

        telemetry_input = torch.cat(
            [
                strength.unsqueeze(-1),

                z,

                teammate_style,

                opponent_style,

                teammate_strength.unsqueeze(-1),

                opponent_strength.unsqueeze(-1),

                mode_z,
            ],
            dim=-1,
        )


        telemetry_pred = (
            self.telemetry_head(
                telemetry_input
            )
        )


        return {
            "win_logit": win_logit,
            "telemetry_pred": telemetry_pred,

            "strength": strength,
            "style": z,

            "team_score": team_score,
            "chemistry": chemistry,
        }


    # ============================================================
    # REGULARISATION
    # ============================================================

    def latent_regularisation(
        self,
    ):

        s = (
            self.strength.weight[
                1:
            ]
            .squeeze(-1)
        )

        z = F.normalize(
            self.style.weight[
                1:
            ],
            dim=-1,
            eps=1e-6,
        )


        # Centre strength.
        s_mean = s.mean()

        strength_mean_loss = (
            s_mean ** 2
        )


        # --------------------------------------------------------
        # Discourage style dimensions from simply encoding s.
        # --------------------------------------------------------

        s_std = (
            s - s.mean()
        ) / (
            s.std()
            + 1e-6
        )

        z_centered = (
            z
            - z.mean(
                dim=0,
                keepdim=True,
            )
        )


        correlation = (
            s_std.unsqueeze(-1)
            * z_centered
        ).mean(
            dim=0
        )


        decorrelation_loss = (
            correlation ** 2
        ).mean()


        # --------------------------------------------------------
        # Shrink chemistry towards zero.
        # --------------------------------------------------------

        chemistry_reg = (
            self.chemistry_matrix
            ** 2
        ).mean()


        return {
            "decorrelation": decorrelation_loss,
            "chemistry": chemistry_reg,
            "strength_mean": strength_mean_loss,
        }


# ================================================================
# 10. CREATE MODEL
# ================================================================

model = HaloStyleStrengthModel(

    num_players=len(
        player_to_idx
    ),

    num_modes=len(
        mode_to_idx
    ),

    style_dim=STYLE_DIM,

    num_telemetry=len(
        TELEMETRY_COLS
    ),

).to(device)


print(
    "\nTrainable parameters:",
    sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    ),
)


# ================================================================
# 11. MOVE BATCH TO DEVICE
# ================================================================

def to_device(batch):

    return {
        key: value.to(device)
        if torch.is_tensor(value)
        else value

        for key, value in batch.items()
    }


# ================================================================
# 12. LOSS
# ================================================================

def calculate_loss(
    model,
    batch,
):

    output = model(
        batch
    )


    # ------------------------------------------------------------
    # GAME OUTCOME LOSS
    # ------------------------------------------------------------

    game_loss = F.binary_cross_entropy_with_logits(

        output["win_logit"],

        batch["win_target"],

        reduction="none",
    )


    # Every series contributes total weight ~1.
    series_weight = batch[
        "series_weight"
    ]


    win_loss = (
        game_loss
        * series_weight
    ).sum() / (
        series_weight.sum()
        + 1e-8
    )


    # ------------------------------------------------------------
    # TELEMETRY LOSS
    # ------------------------------------------------------------

    telemetry_element_loss = (
        F.smooth_l1_loss(

            output["telemetry_pred"],

            batch["telemetry"],

            reduction="none",

            beta=1.0,
        )
    )


    telemetry_mask = (
        batch["telemetry_mask"]
        .float()
    )


    # Mean over available telemetry quantities for each player.
    telemetry_player_loss = (

        telemetry_element_loss
        * telemetry_mask

    ).sum(
        dim=-1
    ) / (

        telemetry_mask.sum(
            dim=-1
        )
        .clamp_min(1.0)
    )


    # ------------------------------------------------------------
    # Very short substitute appearances contain noisier per-minute
    # statistics, so give them somewhat less telemetry weight.
    #
    # sqrt is deliberately gentler than a linear reduction:
    #
    # 25% exposure -> 50% telemetry weight
    # ------------------------------------------------------------

    tele_player_weight = torch.sqrt(
        batch["participation"]
        .clamp_min(1e-6)
    )


    has_telemetry = (
        batch["telemetry_mask"]
        .any(dim=-1)
        .float()
    )


    tele_player_weight = (
        tele_player_weight
        * has_telemetry
    )


    telemetry_loss = (

        telemetry_player_loss
        * tele_player_weight

    ).sum() / (

        tele_player_weight.sum()
        + 1e-8
    )


    # ------------------------------------------------------------
    # REGULARISATION
    # ------------------------------------------------------------

    regs = (
        model.latent_regularisation()
    )


    total_loss = (

        win_loss

        + LAMBDA_TELEMETRY
        * telemetry_loss

        + LAMBDA_DECORRELATION
        * regs["decorrelation"]

        + LAMBDA_CHEMISTRY_REG
        * regs["chemistry"]

        + LAMBDA_STRENGTH_MEAN
        * regs["strength_mean"]
    )


    return {
        "loss": total_loss,
        "win_loss": win_loss,
        "telemetry_loss": telemetry_loss,

        **regs,
    }


# ================================================================
# 13. EVALUATION
# ================================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
):

    model.eval()


    win_loss_sum = 0.0
    win_weight_sum = 0.0

    telemetry_loss_sum = 0.0
    telemetry_weight_sum = 0.0

    brier_sum = 0.0

    correct_sum = 0.0


    for batch in loader:

        batch = to_device(
            batch
        )

        output = model(
            batch
        )


        # --------------------------------------------------------
        # Outcome
        # --------------------------------------------------------

        game_loss = (
            F.binary_cross_entropy_with_logits(

                output["win_logit"],

                batch["win_target"],

                reduction="none",
            )
        )


        weights = batch[
            "series_weight"
        ]


        win_loss_sum += (
            game_loss
            * weights
        ).sum().item()

        win_weight_sum += (
            weights.sum().item()
        )


        probabilities = torch.sigmoid(
            output["win_logit"]
        )


        brier_sum += (

            (
                probabilities
                - batch["win_target"]
            ) ** 2

            * weights

        ).sum().item()


        predicted = (
            probabilities >= 0.5
        ).float()


        correct_sum += (

            (
                predicted
                == batch["win_target"]
            ).float()

            * weights

        ).sum().item()


        # --------------------------------------------------------
        # Telemetry
        # --------------------------------------------------------

        tele_loss = F.smooth_l1_loss(

            output["telemetry_pred"],

            batch["telemetry"],

            reduction="none",
        )


        mask = (
            batch["telemetry_mask"]
            .float()
        )


        player_loss = (

            tele_loss
            * mask

        ).sum(
            -1
        ) / (

            mask.sum(-1)
            .clamp_min(1)
        )


        tele_weight = (
            torch.sqrt(
                batch["participation"]
                .clamp_min(1e-6)
            )

            * batch[
                "telemetry_mask"
            ]
            .any(-1)
            .float()
        )


        telemetry_loss_sum += (

            player_loss
            * tele_weight

        ).sum().item()


        telemetry_weight_sum += (
            tele_weight.sum().item()
        )


    return {

        "win_bce":
            win_loss_sum
            / max(
                win_weight_sum,
                1e-8,
            ),

        "brier":
            brier_sum
            / max(
                win_weight_sum,
                1e-8,
            ),

        "accuracy":
            correct_sum
            / max(
                win_weight_sum,
                1e-8,
            ),

        "telemetry":
            telemetry_loss_sum
            / max(
                telemetry_weight_sum,
                1e-8,
            ),
    }


# ================================================================
# 14. TRAINING
# ================================================================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=LR,

    weight_decay=WEIGHT_DECAY,
)


best_state = None
best_val = float("inf")

epochs_without_improvement = 0


for epoch in range(
    1,
    MAX_EPOCHS + 1,
):

    model.train()


    epoch_loss = 0.0
    batches = 0


    for batch in train_loader:

        batch = to_device(
            batch
        )


        optimizer.zero_grad(
            set_to_none=True
        )


        losses = calculate_loss(
            model,
            batch,
        )


        losses["loss"].backward()


        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP,
        )


        optimizer.step()


        epoch_loss += (
            losses["loss"].item()
        )

        batches += 1


    train_metrics = evaluate(
        model,
        train_loader,
    )

    val_metrics = evaluate(
        model,
        val_loader,
    )


    # Primary validation objective:
    #
    # winning is dominant, telemetry secondary.
    val_objective = (

        val_metrics["win_bce"]

        + LAMBDA_TELEMETRY
        * val_metrics["telemetry"]
    )


    if (
        val_objective
        < best_val - 1e-5
    ):

        best_val = (
            val_objective
        )

        best_state = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1


    if (
        epoch == 1
        or epoch % 5 == 0
    ):

        print(
            f"Epoch {epoch:3d} | "
            f"train BCE "
            f"{train_metrics['win_bce']:.4f} | "
            f"val BCE "
            f"{val_metrics['win_bce']:.4f} | "
            f"val Brier "
            f"{val_metrics['brier']:.4f} | "
            f"val acc "
            f"{val_metrics['accuracy']:.3f} | "
            f"val telemetry "
            f"{val_metrics['telemetry']:.4f}"
        )


    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print(
            f"Early stopping at epoch "
            f"{epoch}"
        )

        break


if best_state is not None:

    model.load_state_dict(
        best_state
    )


# ================================================================
# 15. FINAL VALIDATION
# ================================================================

val_metrics = evaluate(
    model,
    val_loader,
)


print("\nBest validation:")

for key, value in (
    val_metrics.items()
):

    print(
        f"{key:12s}: {value:.5f}"
    )


# ================================================================
# 16. EXTRACT LEARNED STRENGTH + STYLE EMBEDDINGS
# ================================================================

model.eval()


with torch.no_grad():

    latent_strength = (
        model.strength.weight[
            1:
        ]
        .squeeze(-1)
        .cpu()
        .numpy()
    )


    latent_style = (
        F.normalize(
            model.style.weight[
                1:
            ],
            dim=-1,
            eps=1e-6,
        )
        .cpu()
        .numpy()
    )


# ------------------------------------------------
# Turn latent strength into a human-readable scale.
#
# This DOES NOT change the model.
#
# Mean = 1500
# SD   = 100
# ------------------------------------------------

strength_mean = (
    latent_strength.mean()
)

strength_std = (
    latent_strength.std()
)

if strength_std < 1e-8:
    strength_std = 1.0


display_rating = (

    1500

    + 100
    * (
        latent_strength
        - strength_mean
    )
    / strength_std
)


# ================================================================
# 17. LATEST GAMERTAG FOR DISPLAY
# ================================================================

latest_names = (
    train_df
    .sort("EffectiveStartedAt")
    .group_by("XboxXuid")
    .agg(
        pl.col(
            "GamertagSnapshot"
        )
        .last()
        .alias(
            "GamertagSnapshot"
        )
    )
)


name_lookup = {
    xuid: name
    for xuid, name
    in latest_names.iter_rows()
}


idx_to_player = {
    idx: xuid
    for xuid, idx
    in player_to_idx.items()
}


result = {

    "XboxXuid": [],

    "GamertagSnapshot": [],

    "StrengthLatent": [],

    "StrengthRating": [],
}


for d in range(STYLE_DIM):

    result[
        f"Style_{d}"
    ] = []


for embedding_index in range(
    1,
    len(player_to_idx) + 1,
):

    row = embedding_index - 1

    xuid = idx_to_player[
        embedding_index
    ]

    result[
        "XboxXuid"
    ].append(
        xuid
    )

    result[
        "GamertagSnapshot"
    ].append(
        name_lookup.get(
            xuid,
            xuid,
        )
    )

    result[
        "StrengthLatent"
    ].append(
        float(
            latent_strength[row]
        )
    )

    result[
        "StrengthRating"
    ].append(
        float(
            display_rating[row]
        )
    )


    for d in range(
        STYLE_DIM
    ):

        result[
            f"Style_{d}"
        ].append(
            float(
                latent_style[
                    row,
                    d,
                ]
            )
        )


player_embeddings = (
    pl.DataFrame(result)
    .sort(
        "StrengthRating",
        descending=True,
    )
)


print(
    "\nLearned player representation:"
)

print(
    player_embeddings
)


player_embeddings.write_parquet(
    "player_embeddings.parquet"
)


print(
    "\nSaved player_embeddings.parquet"
)