# ============================================================
# CROWDFLOW — INTERACTIVE PEDESTRIAN TRAJECTORY SIMULATOR
# Streamlit + Plotly
#
# Uses the trained checkpoints and processed folds created by
# the CrowdFlow notebooks. No training or checkpoint changes.
# ============================================================

from __future__ import annotations

import os
import pickle
import time
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ------------------------------------------------------------
# 1. APP CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="CrowdFlow | Pedestrian Simulator",
    page_icon="🚶",
    layout="wide",
    initial_sidebar_state="expanded",
)

OBS_FRAMES = 8
PRED_FRAMES = 12
INPUT_DIM = 4
HIDDEN_DIM = 64
LATENT_DIM = 16
NEIGHBOR_RADIUS = 3.0

SCENES = ["eth", "hotel", "zara01", "zara02", "students03"]
SCENE_LABELS = {
    "eth": "ETH",
    "hotel": "HOTEL",
    "zara01": "ZARA01",
    "zara02": "ZARA02",
    "students03": "STUDENTS03",
}

MODEL_LABELS = {
    "baseline": "Baseline LSTM-CVAE",
    "stgat": "ST-GAT-CVAE",
    "social_force": "ST-GAT-CVAE + Social Force (raw)",
    "hybrid": "ST-GAT-CVAE + Final Hybrid Correction",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_project_root() -> Path:
    """Find the CrowdFlow folder from this app.py location."""
    here = Path(__file__).resolve().parent
    candidates = [here, *here.parents]
    for candidate in candidates:
        if (
            (candidate / "data" / "processed").exists()
            and (candidate / "models").exists()
        ):
            return candidate
    return here


PROJECT_DIR = find_project_root()
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models"
RESULT_DIR = PROJECT_DIR / "results"


# ------------------------------------------------------------
# 2. CHECKPOINT-COMPATIBLE BASELINE LSTM-CVAE
# ------------------------------------------------------------

class CrowdFlowLSTMCVAE(nn.Module):
    def __init__(
        self,
        input_dim=INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM,
        prediction_steps=PRED_FRAMES,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.prediction_steps = prediction_steps

        self.motion_encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.future_encoder = nn.LSTM(
            input_size=2,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.prior_network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.prior_mu = nn.Linear(hidden_dim, latent_dim)
        self.prior_logvar = nn.Linear(hidden_dim, latent_dim)

        self.posterior_network = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
        )
        self.posterior_mu = nn.Linear(hidden_dim, latent_dim)
        self.posterior_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder_init = nn.Linear(
            hidden_dim + latent_dim, hidden_dim
        )
        self.decoder = nn.GRUCell(
            2 + hidden_dim + latent_dim, hidden_dim
        )
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, X, Y=None, teacher_forcing_ratio=1.0):
        X = X.permute(1, 0, 2)
        if Y is not None:
            Y = Y.permute(1, 0, 2)

        _, (hidden, _) = self.motion_encoder(X)
        context = hidden[-1]
        last_position = X[:, -1, :2]

        prior_features = self.prior_network(context)
        prior_mu = self.prior_mu(prior_features)
        prior_logvar = self.prior_logvar(prior_features)

        posterior_mu = None
        posterior_logvar = None

        if Y is not None:
            previous_positions = torch.cat(
                [last_position.unsqueeze(1), Y[:, :-1, :]], dim=1
            )
            future_displacements = Y - previous_positions
            _, (future_hidden, _) = self.future_encoder(
                future_displacements
            )
            posterior_input = torch.cat(
                [context, future_hidden[-1]], dim=-1
            )
            posterior_features = self.posterior_network(
                posterior_input
            )
            posterior_mu = self.posterior_mu(posterior_features)
            posterior_logvar = self.posterior_logvar(
                posterior_features
            )
            z = posterior_mu + torch.randn_like(posterior_mu) * torch.exp(
                0.5 * torch.clamp(posterior_logvar, -10, 10)
            )
        else:
            # The app uses predict_baseline_prior_mean() for deterministic
            # inference, so this branch is only a safe fallback.
            z = prior_mu

        decoder_hidden = torch.tanh(
            self.decoder_init(torch.cat([context, z], dim=-1))
        )
        previous_position = last_position
        predictions = []

        for t in range(self.prediction_steps):
            decoder_input = torch.cat(
                [previous_position, context, z], dim=-1
            )
            decoder_hidden = self.decoder(
                decoder_input, decoder_hidden
            )
            displacement = self.output_layer(decoder_hidden)
            predicted_position = previous_position + displacement
            predictions.append(predicted_position)
            if Y is not None and t < self.prediction_steps - 1:
                if teacher_forcing_ratio >= 1.0:
                    previous_position = Y[:, t, :]
                elif teacher_forcing_ratio <= 0.0:
                    previous_position = predicted_position
                else:
                    use_actual = (
                        torch.rand(Y.shape[0], 1, device=Y.device)
                        < teacher_forcing_ratio
                    )
                    previous_position = torch.where(
                        use_actual, Y[:, t, :], predicted_position
                    )
            else:
                previous_position = predicted_position

        predictions = torch.stack(predictions, dim=1).permute(1, 0, 2)
        return {
            "predictions": predictions,
            "prior_mu": prior_mu,
            "prior_logvar": prior_logvar,
            "posterior_mu": posterior_mu,
            "posterior_logvar": posterior_logvar,
        }


@torch.inference_mode()
def predict_baseline_prior_mean(model, X):
    """Exact deterministic prior-mean inference used in the baseline notebook."""
    model.eval()
    pedestrian_major = X.permute(1, 0, 2)
    _, (hidden, _) = model.motion_encoder(pedestrian_major)
    context = hidden[-1]
    prior_features = model.prior_network(context)
    z = model.prior_mu(prior_features)
    previous_position = pedestrian_major[:, -1, :2]
    decoder_hidden = torch.tanh(
        model.decoder_init(torch.cat([context, z], dim=-1))
    )
    predictions = []
    for _ in range(PRED_FRAMES):
        decoder_input = torch.cat(
            [previous_position, context, z], dim=-1
        )
        decoder_hidden = model.decoder(decoder_input, decoder_hidden)
        displacement = model.output_layer(decoder_hidden)
        previous_position = previous_position + displacement
        predictions.append(previous_position)
    return torch.stack(predictions, dim=1).permute(1, 0, 2)


# ------------------------------------------------------------
# 3. CHECKPOINT-COMPATIBLE ST-GAT-CVAE
# ------------------------------------------------------------

class SpatialGraphAttention(nn.Module):
    def __init__(self, input_dim=HIDDEN_DIM, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.query = nn.Linear(input_dim, hidden_dim)
        self.key = nn.Linear(input_dim, hidden_dim)
        self.value = nn.Linear(input_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, hidden_dim)
        self.scale = hidden_dim ** 0.5

    def forward(self, features, adjacency):
        Q = self.query(features)
        K = self.key(features)
        V = self.value(features)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        scores = scores.masked_fill(adjacency <= 0, -1e9)
        attention = torch.softmax(scores, dim=-1)
        social = torch.matmul(attention, V)
        return F.relu(self.output(social)), attention


class CrowdFlowSTGATCVAE(nn.Module):
    def __init__(
        self,
        input_dim=INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM,
        pred_frames=PRED_FRAMES,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.pred_frames = pred_frames

        self.motion_encoder = nn.LSTM(
            input_dim, hidden_dim, batch_first=True
        )
        self.graph_attention = SpatialGraphAttention(
            hidden_dim, hidden_dim
        )
        self.fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        self.temporal_encoder = nn.LSTM(
            hidden_dim, hidden_dim, batch_first=True
        )
        self.prior = nn.Linear(hidden_dim, latent_dim * 2)
        self.future_encoder = nn.LSTM(
            2, hidden_dim, batch_first=True
        )
        self.posterior = nn.Linear(
            hidden_dim * 2, latent_dim * 2
        )
        self.initial_decoder = nn.Linear(
            hidden_dim + latent_dim, hidden_dim
        )
        self.decoder = nn.GRUCell(
            2 + latent_dim + hidden_dim, hidden_dim
        )
        self.output_layer = nn.Linear(hidden_dim, 2)

    def forward(
        self, X, adjacency_sequence, Y=None, sample_latent=True
    ):
        X = X.float()
        adjacency_sequence = adjacency_sequence.float()
        motion_input = X.permute(1, 0, 2)
        motion_outputs, _ = self.motion_encoder(motion_input)

        social_sequence = []
        attention_weights = []
        for t in range(X.shape[0]):
            frame_features = motion_outputs[:, t, :]
            social_features, attention = self.graph_attention(
                frame_features, adjacency_sequence[t]
            )
            fused = self.fusion(
                torch.cat([frame_features, social_features], dim=-1)
            )
            social_sequence.append(F.relu(fused))
            attention_weights.append(attention)

        social_sequence = torch.stack(social_sequence, dim=1)
        _, (temporal_hidden, _) = self.temporal_encoder(social_sequence)
        context = temporal_hidden[-1]

        prior_parameters = self.prior(context)
        prior_mu, prior_logvar = torch.chunk(
            prior_parameters, 2, dim=-1
        )
        prior_logvar = torch.clamp(prior_logvar, -10, 10)

        posterior_mu = None
        posterior_logvar = None
        if Y is not None:
            future_input = Y.permute(1, 0, 2)
            _, (future_hidden, _) = self.future_encoder(future_input)
            posterior_parameters = self.posterior(
                torch.cat([context, future_hidden[-1]], dim=-1)
            )
            posterior_mu, posterior_logvar = torch.chunk(
                posterior_parameters, 2, dim=-1
            )
            posterior_logvar = torch.clamp(
                posterior_logvar, -10, 10
            )
            mu, logvar = posterior_mu, posterior_logvar
        else:
            mu, logvar = prior_mu, prior_logvar

        if sample_latent:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            z = mu

        decoder_hidden = torch.tanh(
            self.initial_decoder(torch.cat([context, z], dim=-1))
        )
        previous_position = X[-1, :, :2]
        predictions = []
        for _ in range(self.pred_frames):
            decoder_input = torch.cat(
                [previous_position, z, context], dim=-1
            )
            decoder_hidden = self.decoder(
                decoder_input, decoder_hidden
            )
            displacement = self.output_layer(decoder_hidden)
            previous_position = previous_position + displacement
            predictions.append(previous_position)

        predictions = torch.stack(predictions, dim=0)
        return {
            "predictions": predictions,
            "prior_mu": prior_mu,
            "prior_logvar": prior_logvar,
            "posterior_mu": posterior_mu,
            "posterior_logvar": posterior_logvar,
            "attention_weights": attention_weights,
        }


# ------------------------------------------------------------
# 4. DATA AND CHECKPOINT LOADING
# ------------------------------------------------------------

@st.cache_data(show_spinner="Loading processed CrowdFlow data...")
def load_processed_data(project_path: str):
    processed = Path(project_path) / "data" / "processed"
    relative_path = processed / "CrowdFlow_Normalized_Relative_Folds.pkl"
    absolute_path = processed / "CrowdFlow_Normalized_Folds.pkl"
    scaler_path = processed / "CrowdFlow_Fold_Scalers.pkl"

    required = [relative_path, absolute_path, scaler_path]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required processed file(s) not found:\n" + "\n".join(missing)
        )

    with open(relative_path, "rb") as f:
        relative_folds = pickle.load(f)
    with open(absolute_path, "rb") as f:
        absolute_folds = pickle.load(f)
    with open(scaler_path, "rb") as f:
        fold_scalers = pickle.load(f)

    return relative_folds, absolute_folds, fold_scalers


@st.cache_resource(show_spinner="Loading trained checkpoint...")
def load_model(project_path: str, scene: str, model_type: str):
    root = Path(project_path)
    if model_type == "baseline":
        checkpoint_path = (
            root / "models" / "Baseline_LSTM_CVAE"
            / f"Baseline_LSTM_CVAE_{scene}.pt"
        )
        model = CrowdFlowLSTMCVAE().to(DEVICE)
    elif model_type == "stgat":
        checkpoint_path = (
            root / "models" / "STGAT" / f"STGAT_CVAE_{scene}.pt"
        )
        model = CrowdFlowSTGATCVAE().to(DEVICE)
    else:
        checkpoint_path = (
            root / "models" / "STGAT_Social_Force"
            / f"STGAT_Social_Force_CVAE_{scene}.pt"
        )
        model = CrowdFlowSTGATCVAE().to(DEVICE)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found:\n{checkpoint_path}")

    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=DEVICE, weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


# ------------------------------------------------------------
# 5. GRAPH, COORDINATE AND SOCIAL-FORCE UTILITIES
# ------------------------------------------------------------

def build_adjacency(absolute_sample: Dict[str, Any], scaler) -> torch.Tensor:
    """Build 8 frame-wise adjacency matrices using physical metre distances."""
    absolute_X = np.asarray(absolute_sample["X"], dtype=np.float32)
    n = absolute_X.shape[1]
    position_scale = np.asarray(scaler.scale_[:2], dtype=np.float32)
    adjacency = np.zeros((OBS_FRAMES, n, n), dtype=np.float32)

    for t in range(OBS_FRAMES):
        positions = absolute_X[t, :, :2]
        delta = positions[:, None, :] - positions[None, :, :]
        delta_metres = delta * position_scale
        distances = np.linalg.norm(delta_metres, axis=-1)
        adjacency[t] = (distances <= NEIGHBOR_RADIUS).astype(np.float32)
        np.fill_diagonal(adjacency[t], 1.0)

    return torch.as_tensor(adjacency, dtype=torch.float32, device=DEVICE)


def observed_world_positions(absolute_sample, scaler):
    X_abs = np.asarray(absolute_sample["X"], dtype=np.float32)
    return (
        X_abs[:, :, :2] * np.asarray(scaler.scale_[:2])[None, None, :]
        + np.asarray(scaler.mean_[:2])[None, None, :]
    )


def predictions_to_world(predictions, absolute_sample, scaler):
    pred = predictions.detach().cpu().numpy()
    absolute_X = np.asarray(absolute_sample["X"], dtype=np.float32)
    scale = np.asarray(scaler.scale_[:2], dtype=np.float32)
    mean = np.asarray(scaler.mean_[:2], dtype=np.float32)
    anchor = absolute_X[-1, :, :2] * scale + mean
    return anchor[None, :, :] + pred * scale[None, None, :]


def ground_truth_to_world(relative_Y, absolute_sample, scaler):
    y = np.asarray(relative_Y, dtype=np.float32)
    absolute_X = np.asarray(absolute_sample["X"], dtype=np.float32)
    scale = np.asarray(scaler.scale_[:2], dtype=np.float32)
    mean = np.asarray(scaler.mean_[:2], dtype=np.float32)
    anchor = absolute_X[-1, :, :2] * scale + mean
    return anchor[None, :, :] + y * scale[None, None, :]


def apply_final_hybrid_correction(
    predicted_world: np.ndarray,
    observed_last_velocities_std: np.ndarray,
    scaler,
    scene: str,
) -> np.ndarray:
    """
    Port of the final selected inference-time correction:
    - ETH, HOTEL, ZARA01, ZARA02: density-adaptive Cell 9 configuration.
    - STUDENTS03: previous targeted Cell 10 configuration.
    No checkpoint is changed.
    """
    corrected = np.asarray(predicted_world, dtype=np.float32).copy()
    T, n, _ = corrected.shape
    if n < 2:
        return corrected

    if scene == "students03":
        safe_distance = 0.72
        density_increment = 0.05
        max_density_increment = 0.18
        strength = 0.50
        density_strength_increment = 0.16
        iterations = 6
        max_shift = 0.035
        density_radius = 1.30
    else:
        safe_distance = 0.65
        density_increment = 0.04
        max_density_increment = 0.12
        strength = 0.45
        density_strength_increment = 0.12
        iterations = 5
        max_shift = 0.04
        density_radius = 1.20

    velocity_scale = np.asarray(scaler.scale_[2:4], dtype=np.float32)
    velocity_mean = np.asarray(scaler.mean_[2:4], dtype=np.float32)
    observed_velocities = (
        np.asarray(observed_last_velocities_std, dtype=np.float32)
        * velocity_scale + velocity_mean
    )
    speeds = np.linalg.norm(observed_velocities, axis=1, keepdims=True)
    headings = observed_velocities / np.maximum(speeds, 1e-6)

    def directional_weights(cosine):
        return np.where(
            cosine > 0.5, 1.50,
            np.where(cosine < -0.5, 0.50, 1.00)
        )

    for t in range(T):
        positions = corrected[t].copy()
        for _ in range(iterations):
            delta = positions[None, :, :] - positions[:, None, :]
            distances = np.linalg.norm(delta, axis=2)
            np.fill_diagonal(distances, np.inf)

            local_neighbors = np.sum(distances < density_radius, axis=1)
            density_i = np.minimum(local_neighbors, 3)
            average_pair_density = (
                density_i[:, None] + density_i[None, :]
            ) / 2.0

            pair_safe_distance = safe_distance + np.minimum(
                density_increment * average_pair_density,
                max_density_increment,
            )
            interaction_mask = distances < pair_safe_distance
            if not np.any(interaction_mask):
                break

            directions = delta / np.maximum(distances[:, :, None], 1e-6)
            density_factor = (
                1.0 + density_strength_increment
                * np.minimum(local_neighbors, 3)
            )
            adaptive_strength = strength * density_factor
            pair_strength = (
                adaptive_strength[:, None] + adaptive_strength[None, :]
            ) / 2.0

            cosine_i = np.sum(headings[:, None, :] * directions, axis=2)
            cosine_j = np.sum(headings[None, :, :] * (-directions), axis=2)
            weight_i = directional_weights(cosine_i)
            weight_j = directional_weights(cosine_j)
            anisotropic_weight = (
                (weight_i + weight_j) / (2.0 * 1.50)
            )

            overlap = np.maximum(pair_safe_distance - distances, 0.0)
            repulsion = pair_strength * overlap * anisotropic_weight
            repulsion *= interaction_mask

            shifts = -np.sum(
                repulsion[:, :, None] * directions, axis=1
            )
            shift_norms = np.linalg.norm(shifts, axis=1, keepdims=True)
            scale_factor = np.minimum(
                1.0, max_shift / np.maximum(shift_norms, 1e-8)
            )
            positions += shifts * scale_factor

        corrected[t] = positions

    return corrected


# ------------------------------------------------------------
# 6. METRICS
# ------------------------------------------------------------

def trajectory_metrics(pred_world, gt_world):
    errors = np.linalg.norm(pred_world - gt_world, axis=-1)
    return {
        "ADE (m)": float(errors.mean()),
        "FDE (m)": float(errors[-1].mean()),
    }


def interaction_metrics(pred_world, collision_threshold=0.50, personal_threshold=0.80):
    T, n, _ = pred_world.shape
    if n < 2:
        return {
            "Collision rate (%)": 0.0,
            "Personal-space violations (%)": 0.0,
            "Windows with collision (%)": 0.0,
            "Minimum distance (m)": np.nan,
        }

    pair_values = []
    windows_with_collision = 0
    min_distance = np.inf
    for t in range(T):
        delta = pred_world[t, :, None, :] - pred_world[t, None, :, :]
        distances = np.linalg.norm(delta, axis=-1)
        pair_distances = distances[np.triu_indices(n, k=1)]
        if pair_distances.size == 0:
            continue
        pair_values.append(pair_distances)
        min_distance = min(min_distance, float(pair_distances.min()))
        if np.any(pair_distances < collision_threshold):
            windows_with_collision += 1

    all_pairs = np.concatenate(pair_values) if pair_values else np.array([])
    if all_pairs.size == 0:
        collision_rate = personal_rate = 0.0
    else:
        collision_rate = float(np.mean(all_pairs < collision_threshold) * 100)
        personal_rate = float(np.mean(all_pairs < personal_threshold) * 100)

    return {
        "Collision rate (%)": collision_rate,
        "Personal-space violations (%)": personal_rate,
        "Windows with collision (%)": windows_with_collision / T * 100,
        "Minimum distance (m)": min_distance,
    }


def pedestrian_scene_indicators(observed_world: np.ndarray, predicted_world: np.ndarray):
    """Compute interpretable motion and crowd indicators for the selected window."""
    observed = np.asarray(observed_world, dtype=float)
    predicted = np.asarray(predicted_world, dtype=float)
    if observed.ndim != 3 or predicted.ndim != 3 or observed.shape[1] == 0:
        return {}

    # Approximate per-frame displacement in metres; frame duration is not assumed.
    observed_steps = np.diff(observed, axis=0)
    predicted_steps = np.diff(
        np.concatenate([observed[-1:, :, :], predicted], axis=0), axis=0
    )
    observed_step_lengths = np.linalg.norm(observed_steps, axis=-1)
    predicted_step_lengths = np.linalg.norm(predicted_steps, axis=-1)

    total_observed_path = observed_step_lengths.sum(axis=0)
    predicted_path = predicted_step_lengths.sum(axis=0)
    start_to_end = np.linalg.norm(predicted[-1] - observed[-1], axis=-1)

    # Pairwise spacing at the last observed frame and across predicted frames.
    def pairwise_distances(points):
        delta = points[:, None, :] - points[None, :, :]
        distances = np.linalg.norm(delta, axis=-1)
        if len(points) > 1:
            distances[np.eye(len(points), dtype=bool)] = np.inf
        return distances

    last_distances = pairwise_distances(observed[-1])
    nearest = np.min(last_distances, axis=1) if len(observed[-1]) > 1 else np.array([np.nan])
    future_min = []
    for frame in predicted:
        d = pairwise_distances(frame)
        if len(frame) > 1:
            future_min.append(float(np.min(d)))
    min_future_gap = float(np.min(future_min)) if future_min else float("nan")

    return {
        "Mean observed movement": float(np.mean(total_observed_path)),
        "Mean predicted path": float(np.mean(predicted_path)),
        "Mean predicted displacement": float(np.mean(start_to_end)),
        "Mean nearest-neighbour gap": float(np.nanmean(nearest)),
        "Minimum predicted crowd gap": min_future_gap,
        "Pedestrians tracked": int(observed.shape[1]),
    }


# ------------------------------------------------------------
# 7. INFERENCE FOR ONE SCENE WINDOW
# ------------------------------------------------------------

def run_prediction(
    scene: str,
    sample_index: int,
    model_type: str,
    relative_folds,
    absolute_folds,
    scalers,
    max_pedestrians: int,
):
    relative_samples = relative_folds[scene]["test"]
    absolute_samples = absolute_folds[scene]["test"]

    absolute_lookup = {
        item["sample_id"]: item for item in absolute_samples
    }
    relative_sample = relative_samples[sample_index]
    sample_id = relative_sample["sample_id"]
    if sample_id not in absolute_lookup:
        raise KeyError(f"Could not align absolute sample {sample_id}")
    absolute_sample = absolute_lookup[sample_id]

    # Keep pedestrian identities aligned across relative/absolute records.
    rel_ids = np.asarray(relative_sample["pedestrian_ids"])
    abs_ids = np.asarray(absolute_sample["pedestrian_ids"])
    if not np.array_equal(rel_ids, abs_ids):
        raise ValueError(
            "Pedestrian IDs are not aligned in this window. "
            "Please use a different sample or verify the processed folds."
        )

    n_original = len(rel_ids)
    n = min(n_original, max_pedestrians)
    if n < 1:
        raise ValueError("This sample has no pedestrians.")

    # Deterministic subset, retaining the same agents for every model.
    relative_sample = dict(relative_sample)
    absolute_sample = dict(absolute_sample)
    for key in ("X", "Y"):
        relative_sample[key] = np.asarray(relative_sample[key])[:, :n, ...]
        absolute_sample[key] = np.asarray(absolute_sample[key])[:, :n, ...]

    scaler = scalers[scene]
    X = torch.as_tensor(
        relative_sample["X"], dtype=torch.float32, device=DEVICE
    )
    Y = torch.as_tensor(
        relative_sample["Y"], dtype=torch.float32, device=DEVICE
    )
    adjacency = build_adjacency(absolute_sample, scaler)

    model_key = "baseline" if model_type == "baseline" else (
        "stgat" if model_type == "stgat" else "social_force"
    )
    model = load_model(str(PROJECT_DIR), scene, model_key)

    start = time.perf_counter()
    with torch.inference_mode():
        if model_type == "baseline":
            pred_tensor = predict_baseline_prior_mean(model, X)
        else:
            output = model(
                X, adjacency, Y=None, sample_latent=False
            )
            pred_tensor = output["predictions"]
    inference_seconds = time.perf_counter() - start

    pred_world = predictions_to_world(
        pred_tensor, absolute_sample, scaler
    )

    if model_type == "hybrid":
        pred_world = apply_final_hybrid_correction(
            pred_world,
            np.asarray(absolute_sample["X"])[-1, :, 2:4],
            scaler,
            scene,
        )

    observed_world = observed_world_positions(absolute_sample, scaler)
    gt_world = ground_truth_to_world(
        relative_sample["Y"], absolute_sample, scaler
    )

    return {
        "scene": scene,
        "sample_id": sample_id,
        "pedestrian_ids": rel_ids[:n],
        "observed": observed_world,
        "ground_truth": gt_world,
        "prediction": pred_world,
        "trajectory_metrics": trajectory_metrics(pred_world, gt_world),
        "interaction_metrics": interaction_metrics(pred_world),
        "inference_ms": inference_seconds * 1000.0,
        "pedestrians_shown": n,
        "pedestrians_in_window": n_original,
    }


# ------------------------------------------------------------
# 8. PLOTLY ANIMATED TRAJECTORY FIGURE
# ------------------------------------------------------------

def make_trajectory_figure(results: Dict[str, Dict[str, Any]], animate=True, show_observed=True, show_ground_truth=True):
    model_keys = list(results.keys())
    titles = [MODEL_LABELS[k] for k in model_keys]

    fig = make_subplots(
        rows=1,
        cols=len(model_keys),
        subplot_titles=titles,
        horizontal_spacing=0.06,
    )

    all_points = []
    for result in results.values():
        all_points.extend(
            result["observed"].reshape(-1, 2).tolist()
        )
        all_points.extend(
            result["prediction"].reshape(-1, 2).tolist()
        )

    all_points = np.asarray(all_points, dtype=float)
    if all_points.size:
        # Derive ONE shared, square world-coordinate window from every model.
        # A common half-span prevents one subplot from autoscaling differently.
        finite_points = all_points[np.isfinite(all_points).all(axis=1)]
        if len(finite_points):
            x_min, y_min = np.min(finite_points, axis=0)
            x_max, y_max = np.max(finite_points, axis=0)
            center_x = (x_min + x_max) / 2.0
            center_y = (y_min + y_max) / 2.0
            half_span = max(
                (x_max - x_min) / 2.0,
                (y_max - y_min) / 2.0,
                0.5,
            ) * 1.12
            x_range = [center_x - half_span, center_x + half_span]
            y_range = [center_y - half_span, center_y + half_span]
        else:
            x_range = y_range = None
    else:
        x_range = y_range = None

    palette = [
        "#2563eb", "#ea580c", "#16a34a", "#9333ea", "#0891b2",
        "#ca8a04", "#db2777", "#4b5563", "#65a30d", "#7c3aed",
        "#0f766e", "#c2410c", "#1d4ed8", "#be123c", "#475569",
    ]

    max_frames = PRED_FRAMES
    frames = []

    for col, key in enumerate(model_keys, start=1):
        r = results[key]
        obs = r["observed"]
        pred = r["prediction"]
        gt = r["ground_truth"]
        n = pred.shape[1]

        for agent in range(n):
            color = palette[agent % len(palette)]
            if show_observed:
                fig.add_trace(
                    go.Scatter(
                        x=obs[:, agent, 0],
                        y=obs[:, agent, 1],
                        mode="lines",
                        line=dict(color=color, width=2, dash="dash"),
                        opacity=0.75,
                        name=f"Pedestrian {agent+1} observed",
                        legendgroup=f"ped{agent}",
                        showlegend=False,
                        hovertemplate="Observed<br>x=%{x:.2f} m<br>y=%{y:.2f} m<extra></extra>",
                    ),
                    row=1, col=col,
                )
            if show_ground_truth:
                fig.add_trace(
                    go.Scatter(
                        x=gt[:, agent, 0],
                        y=gt[:, agent, 1],
                        mode="lines",
                        line=dict(color=color, width=1, dash="dot"),
                        opacity=0.35,
                        name=f"Pedestrian {agent+1} ground truth",
                        legendgroup=f"ped{agent}",
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=1, col=col,
                )
            fig.add_trace(
                go.Scatter(
                    x=pred[:, agent, 0],
                    y=pred[:, agent, 1],
                    mode="lines",
                    line=dict(color=color, width=2.5),
                    name=f"Pedestrian {agent+1} predicted",
                    legendgroup=f"ped{agent}",
                    showlegend=False,
                    hovertemplate="Predicted<br>x=%{x:.2f} m<br>y=%{y:.2f} m<extra></extra>",
                ),
                row=1, col=col,
            )
            # Current-position marker, initially at the final observed location.
            fig.add_trace(
                go.Scatter(
                    x=[obs[-1, agent, 0]],
                    y=[obs[-1, agent, 1]],
                    mode="markers",
                    marker=dict(size=9, color=color, line=dict(width=1, color="white")),
                    name=f"Pedestrian {agent+1}",
                    legendgroup=f"ped{agent}",
                    showlegend=False,
                ),
                row=1, col=col,
            )

        # Collision rings for the first prediction frame are added as a separate
        # overlay. They are updated in animation frames below.
        for t in range(max_frames):
            pass

    # Build Plotly animation frames. Trace order per model:
    # 4 traces per pedestrian: observed, ground truth, predicted, moving marker.
    traces_per_agent = 1 + int(show_observed) + int(show_ground_truth) + 1
    traces_per_model = traces_per_agent * next(iter(results.values()))["prediction"].shape[1]
    for frame_index in range(max_frames):
        frame_data = []
        frame_traces = []
        for model_col, key in enumerate(model_keys):
            r = results[key]
            pred = r["prediction"]
            n = pred.shape[1]
            for agent in range(n):
                # For each agent, only update the moving marker trace.
                local_trace = agent * traces_per_agent + traces_per_agent - 1
                global_trace = model_col * traces_per_model + local_trace
                frame_data.append(
                    go.Scatter(
                        x=[pred[frame_index, agent, 0]],
                        y=[pred[frame_index, agent, 1]],
                        mode="markers",
                        marker=dict(
                            size=10,
                            color=palette[agent % len(palette)],
                            line=dict(width=1, color="white"),
                        ),
                    )
                )
                frame_traces.append(global_trace)
        frames.append(
            go.Frame(
                data=frame_data,
                traces=frame_traces,
                name=str(frame_index + 1),
            )
        )

    fig.frames = frames if animate else []
    fig.update_layout(
        height=520,
        margin=dict(l=48, r=28, t=72, b=82),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.72)",
        font=dict(family="Inter, Arial, sans-serif", color="#e2e8f0", size=12),
        showlegend=False,
        hovermode="closest",
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.02,
                y=-0.18,
                buttons=[
                    dict(
                        label="▶ Play",
                        method="animate",
                        args=[
                            None,
                            {
                                "frame": {"duration": 350, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 150},
                            },
                        ],
                    ),
                    dict(
                        label="Ⅱ Pause",
                        method="animate",
                        args=[
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                x=0.22,
                y=-0.18,
                len=0.74,
                currentvalue={"prefix": "Prediction frame: "},
                steps=[
                    dict(
                        label=str(i + 1),
                        method="animate",
                        args=[
                            [str(i + 1)],
                            {
                                "mode": "immediate",
                                "frame": {"duration": 0, "redraw": True},
                                "transition": {"duration": 0},
                            },
                        ],
                    )
                    for i in range(max_frames)
                ],
            )
        ],
    )

    if not animate:
        fig.update_layout(updatemenus=[], sliders=[])

    for col in range(1, len(model_keys) + 1):
        fig.update_xaxes(
            title_text="X position (m)",
            range=x_range,
            constrain="domain",
            autorange=False,
            gridcolor="rgba(148,163,184,0.16)",
            zerolinecolor="rgba(148,163,184,0.28)",
            linecolor="rgba(148,163,184,0.28)",
            row=1, col=col,
        )
        fig.update_yaxes(
            title_text="Y position (m)" if col == 1 else "",
            range=y_range,
            autorange=False,
            scaleanchor=f"x{'' if col == 1 else col}",
            scaleratio=1,
            constrain="domain",
            gridcolor="rgba(148,163,184,0.16)",
            zerolinecolor="rgba(148,163,184,0.28)",
            linecolor="rgba(148,163,184,0.28)",
            row=1,
            col=col,
        )

    return fig


# ------------------------------------------------------------
# 9. SIDEBAR AND APP CONTENT
# ------------------------------------------------------------

st.markdown(
    """
    <style>
    /* Overall visual system */
    .stApp {
        background:
            radial-gradient(ellipse at 50% -15%, rgba(37, 99, 235, .16), transparent 42%),
            #0b1020;
        color: #eef2ff;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111a2e 0%, #0d1425 100%);
        border-right: 1px solid rgba(148, 163, 184, .16);
    }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] label {
        color: #e2e8f0 !important;
    }
    .block-container {
        padding-top: 2.8rem !important;
        padding-bottom: 1.6rem;
        padding-left: 2rem;
        padding-right: 2rem;
        max-width: 1580px;
    }
    [data-testid="stVerticalBlock"] { gap: .55rem; }
    h2, h3 { color: #f1f5f9 !important; margin-bottom: .3rem !important; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(30,41,59,.82), rgba(15,23,42,.92));
        border: 1px solid rgba(148,163,184,.18);
        padding: 10px 13px;
        border-radius: 12px;
        min-height: 78px;
    }
    [data-testid="stSlider"] { padding-top: 0; padding-bottom: .25rem; }
    [data-testid="stRadio"] [role="radiogroup"] { gap: .45rem; }
    div[data-testid="stHorizontalBlock"] { gap: .8rem; }
    .scene-summary {
        margin-top: .8rem; padding: 12px 13px;
        border: 1px solid rgba(96,165,250,.22); border-radius: 12px;
        background: linear-gradient(145deg, rgba(30,64,175,.16), rgba(15,23,42,.72));
    }
    .scene-summary .eyebrow {
        color: #94a3b8; font-size: .72rem; text-transform: uppercase;
        letter-spacing: .08em; font-weight: 700;
    }
    .scene-summary .scene-name {
        color: #f8fafc; font-size: 1.05rem; font-weight: 800; margin: 3px 0 7px;
    }
    .scene-summary .scene-detail { color: #cbd5e1; font-size: .8rem; line-height: 1.5; }
    .ready-panel {
        margin-top: .35rem;
        padding: 13px 17px;
        border: 1px solid rgba(56,189,248,.24);
        border-left: 3px solid #38bdf8;
        border-radius: 11px;
        background: linear-gradient(100deg, rgba(14,116,144,.18), rgba(30,41,59,.62));
    }
    .ready-title { color: #e0f2fe; font-size: .95rem; font-weight: 800; }
    .ready-copy { color: #cbd5e1; font-size: .84rem; margin-top: 3px; }
    .ready-hint { color: #94a3b8; font-size: .77rem; margin-top: 4px; }
    .crowdflow-hero {
        text-align: center;
        min-height: 118px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        padding: 1.15rem 1.25rem 1rem;
        margin: 0 auto .8rem;
        overflow: visible;
        border: 1px solid rgba(96, 165, 250, .35);
        border-radius: 20px;
        background: linear-gradient(115deg, rgba(30, 64, 175, .28), rgba(15, 23, 42, .72) 55%, rgba(8, 145, 178, .18));
        box-shadow: 0 14px 38px rgba(0, 0, 0, .24), inset 0 1px rgba(255,255,255,.06);
    }
    .crowdflow-hero h1 {
        margin: 0;
        color: #f8fafc;
        font-size: clamp(1.9rem, 3.2vw, 2.65rem);
        line-height: 1.22;
        font-weight: 850;
        letter-spacing: .045em;
        text-shadow: 0 0 24px rgba(96, 165, 250, .38);
    }
    .crowdflow-hero p {
        margin: .55rem 0 0;
        color: #bfdbfe;
        font-size: 1rem;
        letter-spacing: .015em;
    }
    /* Compact scene picker: one concise button per dataset scene. */
    div.stButton > button[kind="secondary"] {
        min-height: 1.85rem;
        padding: .18rem .5rem;
        border-radius: 8px;
        font-size: .78rem;
        font-weight: 700;
        margin-bottom: -.48rem;
    }
    div.stButton > button[kind="primary"] {
        min-height: 2.2rem;
        padding: .3rem .6rem;
        border-radius: 9px;
        font-size: .84rem;
        font-weight: 750;
    }
    h2, h3 { color: #f1f5f9 !important; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(30,41,59,.8), rgba(15,23,42,.85));
        border: 1px solid rgba(148,163,184,.16);
        padding: 14px 16px;
        border-radius: 14px;
    }
    [data-testid="stDataFrame"], .stPlotlyChart {
        border-radius: 14px;
        overflow: hidden;
    }
    div.stButton > button[kind="primary"] {
        border: 0;
        border-radius: 12px;
        min-height: 2.8rem;
        font-weight: 750;
        background: linear-gradient(90deg, #2563eb, #0891b2);
        box-shadow: 0 8px 22px rgba(37,99,235,.25);
    }
    div.stButton > button[kind="primary"]:hover {
        border: 0;
        filter: brightness(1.12);
    }
    </style>
    <div class="crowdflow-hero">
        <h1>🚶 CROWD FLOW</h1>
        <p>Intelligent pedestrian trajectory prediction · Social interaction · Crowd safety</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    Evaluate trained pedestrian trajectory models on held-out ETH/UCY test windows.
    Compare observed movement, ground truth and predicted paths.
    """
)

# Load processed folds and display the scene selector on the left,
# with all simulator parameters grouped on the right.
try:
    relative_folds, absolute_folds, fold_scalers = load_processed_data(str(PROJECT_DIR))
except Exception as exc:
    st.error(f"Could not load processed data: {exc}")
    st.stop()

if "selected_scene" not in st.session_state:
    st.session_state["selected_scene"] = "eth"

scene_descriptions = {
    "eth": "ETH pedestrian environment",
    "hotel": "HOTEL pedestrian environment",
    "zara01": "ZARA sequence 01",
    "zara02": "ZARA sequence 02",
    "students03": "STUDENTS sequence 03",
}

scene_panel, settings_panel = st.columns([0.72, 2.28], gap="medium")

with scene_panel:
    st.subheader("Scene")
    st.caption("Choose a dataset")

    # Use a native keyed Streamlit radio selector rather than action buttons.
    # The widget owns selected_scene state, so each selection triggers a
    # reliable rerun and refreshes all scene-dependent controls and results.
    st.radio(
        "Pedestrian dataset",
        options=SCENES,
        format_func=lambda option: (
            f"{SCENE_LABELS[option]}  ·  "
            f"{len(relative_folds[option]['test']):,} test windows"
        ),
        key="selected_scene",
        label_visibility="collapsed",
        help="Select ETH, HOTEL, ZARA01, ZARA02 or STUDENTS03.",
    )

scene = st.session_state["selected_scene"]
test_count = len(relative_folds[scene]["test"])

with scene_panel:
    st.markdown(
        f"""
        <div class="scene-summary">
          <div class="eyebrow">Selected environment</div>
          <div class="scene-name">{SCENE_LABELS[scene]}</div>
          <div class="scene-detail">
            <b>{test_count:,}</b> held-out test windows<br>
            <b>{OBS_FRAMES}</b> observed frames · <b>{PRED_FRAMES}</b> predicted frames<br>
            Real pedestrian trajectory data
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with settings_panel:
    st.subheader("Simulator settings")
    st.caption("Set the test window, crowd size and models to evaluate.")

    setting_a, setting_b = st.columns([1.15, 1.0], gap="large")
    with setting_a:
        sample_index = st.slider(
            "Test window",
            min_value=0,
            max_value=max(test_count - 1, 0),
            value=min(int(st.session_state.get(f"window_{scene}", 0)), max(test_count - 1, 0)),
            key=f"window_{scene}",
            help="Choose a held-out real pedestrian trajectory window.",
        )
        available_pedestrians = len(
            relative_folds[scene]["test"][sample_index]["pedestrian_ids"]
        )
        pedestrian_limit = max(1, min(40, available_pedestrians))
        default_pedestrians = min(20, pedestrian_limit)
        max_pedestrians = st.slider(
            "Pedestrians to simulate",
            min_value=1,
            max_value=pedestrian_limit,
            value=min(
                int(st.session_state.get(f"ped_count_{scene}_{sample_index}", default_pedestrians)),
                pedestrian_limit,
            ),
            step=1,
            key=f"ped_count_{scene}_{sample_index}",
            help="Choose how many pedestrians to include in the simulation.",
        )

    with setting_b:
        mode = st.radio(
            "Model comparison",
            ["Compare all three", "Select one model"],
            index=0,
            key="crowdflow_comparison_mode",
        )
        if mode == "Select one model":
            selected_model = st.selectbox(
                "Model",
                ["baseline", "stgat", "hybrid"],
                format_func=lambda x: MODEL_LABELS[x],
                key="crowdflow_selected_model",
            )
            model_types = [selected_model]
        else:
            model_types = ["baseline", "stgat", "hybrid"]

    st.markdown("**Simulation overview**")
    overview_cols = st.columns(4, gap="small")
    overview_cols[0].metric("Observed history", f"{OBS_FRAMES} frames")
    overview_cols[1].metric("Prediction horizon", f"{PRED_FRAMES} frames")
    overview_cols[2].metric("Pedestrians selected", f"{max_pedestrians} / {available_pedestrians}")
    overview_cols[3].metric("Social interaction radius", f"{NEIGHBOR_RADIUS:.1f} m")
    st.caption("Frame lengths and social radius are fixed to the trained model configuration.")

    run_button = st.button(
        "▶  Run simulation",
        type="primary",
        use_container_width=True,
        key="run_crowdflow_simulation",
    )


# Validate expected scenes and data partitions.
if scene not in relative_folds or scene not in absolute_folds:
    st.error(f"Scene '{scene}' is missing from one of the processed fold files.")
    st.stop()

if test_count == 0:
    st.warning("There are no test windows available for this scene.")
    st.stop()


# ------------------------------------------------------------
# 10. RUN SELECTED MODELS
# ------------------------------------------------------------

if run_button or "crowdflow_last_results" not in st.session_state:
    computed = {}
    progress = st.progress(0, text="Preparing selected scene...")
    status = st.empty()

    try:
        for idx, model_type in enumerate(model_types, start=1):
            status.info(f"Running {MODEL_LABELS[model_type]}...")
            computed[model_type] = run_prediction(
                scene=scene,
                sample_index=sample_index,
                model_type=model_type,
                relative_folds=relative_folds,
                absolute_folds=absolute_folds,
                scalers=fold_scalers,
                max_pedestrians=max_pedestrians,
            )
            progress.progress(
                idx / len(model_types),
                text=f"Completed {MODEL_LABELS[model_type]}",
            )

        st.session_state["crowdflow_last_results"] = computed
        st.session_state["crowdflow_last_signature"] = (
            scene, sample_index, max_pedestrians, tuple(model_types)
        )
        status.empty()
        progress.empty()
    except Exception as exc:
        status.empty()
        progress.empty()
        st.exception(exc)
        st.stop()


signature = (scene, sample_index, max_pedestrians, tuple(model_types))
if (
    st.session_state.get("crowdflow_last_signature") != signature
    and not run_button
):
    st.markdown(
        f"""
        <div class="ready-panel">
          <div class="ready-title">Simulation setup ready</div>
          <div class="ready-copy">
            {SCENE_LABELS[scene]} · Test window {sample_index + 1} ·
            {max_pedestrians} pedestrians · {len(model_types)} model(s) selected
          </div>
          <div class="ready-hint">Select <b>Run simulation</b> above to generate updated trajectories and metrics.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

results = st.session_state.get("crowdflow_last_results", {})
if not results:
    st.markdown(
        """
        <div class="ready-panel">
          <div class="ready-title">Ready for your first simulation</div>
          <div class="ready-copy">Your scene and simulator settings are configured.</div>
          <div class="ready-hint">Select <b>Run simulation</b> to generate trajectory predictions and crowd indicators.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()


# ------------------------------------------------------------
# 11. SELECTED WINDOW SUMMARY
# ------------------------------------------------------------

first_result = next(iter(results.values()))
st.subheader(f"{SCENE_LABELS[scene]}  /  Test window {sample_index + 1}")
st.caption(
    f"Sample {first_result['sample_id']} · "
    f"{first_result['pedestrians_shown']} of "
    f"{first_result['pedestrians_in_window']} pedestrians included · "
    f"{len(results)} model(s) evaluated"
)


# ------------------------------------------------------------
# 12. TRAJECTORY VISUALIZATION
# ------------------------------------------------------------

st.subheader("Pedestrian movement and trajectory comparison")
st.caption(
    "Each panel shows the same selected pedestrians under a different model. "
    "The animation controls are beneath the charts."
)

# A dedicated legend row keeps labels completely separate from the plot area.
legend_cols = st.columns(3)
legend_items = [
    ("Observed history", "Dashed line", "dashed"),
    ("Ground-truth future", "Dotted line", "dotted"),
    ("Model prediction", "Solid line", "solid"),
]
for col, (label, style, line_style) in zip(legend_cols, legend_items):
    col.markdown(
        f"<div style='padding:10px 12px;border:1px solid rgba(148,163,184,.2);"
        f"border-radius:10px;background:rgba(30,41,59,.55);'>"
        f"<span style='display:inline-block;width:30px;border-top:3px "
        f"{line_style} #cbd5e1;vertical-align:middle;margin-right:9px;'></span>"
        f"<span style='font-weight:650;color:#e2e8f0'>{label}</span>"
        f"<span style='display:block;color:#94a3b8;font-size:12px;margin-left:34px'>{style}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

fig = make_trajectory_figure(
    results,
    animate=True,
    show_observed=True,
    show_ground_truth=True,
)
st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False, "scrollZoom": True})

st.markdown("#### Pedestrian scene indicators")
indicator_result = pedestrian_scene_indicators(
    first_result["observed"], first_result["prediction"]
)
indicator_order = [
    "Mean observed movement",
    "Mean predicted path",
    "Mean predicted displacement",
    "Mean nearest-neighbour gap",
    "Minimum predicted crowd gap",
    "Pedestrians tracked",
]
indicator_titles = {
    "Mean observed movement": "Mean observed path",
    "Mean predicted path": "Mean predicted path",
    "Mean predicted displacement": "Mean future displacement",
    "Mean nearest-neighbour gap": "Mean nearest-neighbour gap",
    "Minimum predicted crowd gap": "Minimum future gap",
    "Pedestrians tracked": "Pedestrians tracked",
}
indicator_cols = st.columns(3)
for i, key in enumerate(indicator_order):
    value = indicator_result.get(key, float("nan"))
    if key == "Pedestrians tracked":
        shown = str(value)
    elif pd.isna(value):
        shown = "N/A"
    else:
        shown = f"{value:.2f} m"
    indicator_cols[i % 3].metric(indicator_titles[key], shown)

nearest_gap = indicator_result.get("Mean nearest-neighbour gap", float("nan"))
if not pd.isna(nearest_gap):
    if nearest_gap < 0.5:
        st.warning("Crowd spacing indication: pedestrians are closely spaced in the final observed frame.")
    elif nearest_gap < 1.0:
        st.info("Crowd spacing indication: moderate nearest-neighbour spacing in the final observed frame.")
    else:
        st.success("Crowd spacing indication: wider nearest-neighbour spacing in the final observed frame.")

st.caption(
    "Movement and spacing indicators describe this selected test window only. "
    "The spacing indication is descriptive and is not a safety guarantee."
)


# ------------------------------------------------------------
# 13. MODEL METRICS TABLE
# ------------------------------------------------------------

st.subheader("Model performance for this window")
metric_rows = []
for model_type, result in results.items():
    row = {
        "Model": MODEL_LABELS[model_type],
        **result["trajectory_metrics"],
        **result["interaction_metrics"],
        "Inference time (ms)": result["inference_ms"],
    }
    metric_rows.append(row)

metrics_df = pd.DataFrame(metric_rows)
st.dataframe(
    metrics_df.style.format(
        {
            "ADE (m)": "{:.3f}",
            "FDE (m)": "{:.3f}",
            "Collision rate (%)": "{:.3f}",
            "Personal-space violations (%)": "{:.3f}",
            "Windows with collision (%)": "{:.1f}",
            "Minimum distance (m)": "{:.3f}",
            "Inference time (ms)": "{:.2f}",
        },
        na_rep="N/A",
    ),
    use_container_width=True,
    hide_index=True,
)

st.caption(
    "Window-level metrics are computed from the pedestrians displayed in this "
    "simulation. They are not a replacement for the full held-out test-set "
    "evaluation reported in the saved CSV files."
)


# ------------------------------------------------------------
# 14. SAVED FIVE-SCENE EVALUATION RESULTS
# ------------------------------------------------------------

st.divider()
st.subheader("Full test-set evaluation — all five scenes")
st.caption(
    "Published metrics are read directly from the saved evaluation CSV files. "
    "Empty fields and columns that contain no results are excluded."
)

hybrid_summary_path = (
    RESULT_DIR / "Social_Force" / "Social_Force_Final_Hybrid_Scene_Results.csv"
)
baseline_summary_path = RESULT_DIR / "Baseline_LSTM_CVAE_Test_Results.csv"
stgat_summary_path = RESULT_DIR / "STGAT" / "STGAT_Test_Results.csv"

evaluation_sources = [
    ("Baseline LSTM-CVAE", baseline_summary_path),
    ("ST-GAT-CVAE", stgat_summary_path),
    ("Final hybrid evaluation", hybrid_summary_path),
]

def prepare_evaluation_table(csv_path: Path):
    """Load one evaluation file and remove fields with no usable values."""
    table = pd.read_csv(csv_path)

    # Treat common textual null markers as missing values.
    table = table.replace(
        to_replace=r"^\\s*(none|null|nan|n/a|na)\\s*$",
        value=np.nan,
        regex=True,
    )

    # Drop completely empty columns and rows.
    table = table.dropna(axis=1, how="all").dropna(axis=0, how="all")

    # Remove accidental unnamed index columns from CSV exports.
    table = table.loc[
        :, ~table.columns.astype(str).str.match(r"^Unnamed")
    ]

    # Make remaining missing cells visually blank instead of displaying None/NaN.
    table = table.astype(object).where(pd.notna(table), "")

    # Short, readable labels for common evaluation fields.
    friendly_names = {
        "held_out_scene": "Scene",
        "scene": "Scene",
        "test_windows": "Test windows",
        "pedestrians_evaluated": "Pedestrians evaluated",
        "total_pedestrians": "Pedestrians evaluated",
        "ADE_m": "ADE (m)",
        "FDE_m": "FDE (m)",
        "minADE20_m": "minADE (m)",
        "minFDE20_m": "minFDE (m)",
        "collision_rate_percent": "Collision rate (%)",
        "personal_space_violation_rate_percent": "Personal-space violations (%)",
        "windows_with_collision_percent": "Windows with collision (%)",
        "minimum_distance_m": "Minimum distance (m)",
        "min_distance_m": "Minimum distance (m)",
        "evaluation_time_min": "Evaluation time (min)",
        "model": "Model",
    }
    table = table.rename(
        columns={c: friendly_names.get(str(c), str(c).replace("_", " ").strip().title())
                 for c in table.columns}
    )

    # Remove duplicate columns that can occur when different source files use
    # equivalent names (e.g. scene and held_out_scene).
    table = table.loc[:, ~table.columns.duplicated()]

    # Round numeric columns for a cleaner dashboard without altering source CSVs.
    for column in table.columns:
        numeric = pd.to_numeric(table[column], errors="coerce")
        if numeric.notna().any():
            table[column] = numeric.map(
                lambda value: round(float(value), 4) if pd.notna(value) else ""
            )

    return table


any_evaluation_found = False
for evaluation_label, evaluation_path in evaluation_sources:
    if not evaluation_path.exists():
        continue

    try:
        clean_table = prepare_evaluation_table(evaluation_path)
        if clean_table.empty or len(clean_table.columns) == 0:
            continue

        any_evaluation_found = True
        st.markdown(f"#### {evaluation_label}")
        st.dataframe(
            clean_table,
            use_container_width=True,
            hide_index=True,
        )
    except Exception as exc:
        st.warning(
            f"{evaluation_label} results could not be displayed: {exc}"
        )

if not any_evaluation_found:
    st.info(
        "No usable saved evaluation tables were found. Check that the evaluation "
        "CSV files are present in the results folder."
    )

# ------------------------------------------------------------
# 15. PROJECT STATUS / FOOTER
# ------------------------------------------------------------

with st.expander("Model and simulator notes"):
    st.markdown(
        """
        - **Baseline LSTM-CVAE:** deterministic conditional-prior mean prediction.
        - **ST-GAT-CVAE:** frame-wise spatial graph attention followed by temporal
          interaction encoding and a CVAE decoder.
        - **Raw Social Force:** uses the trained Social Force checkpoint without
          the final inference-time correction.
        - **Final hybrid:** uses the ST-GAT Social Force checkpoint followed by
          the selected scene-specific inference correction. The correction is
          applied to predicted world-coordinate trajectories only.
        - **Graph construction:** neighbours are connected when their observed
          world-coordinate distance is within 3 metres; self-connections are kept.
        - **No training occurs in this application.** Checkpoints are loaded in
          evaluation mode and are not overwritten.
        """
    )

st.caption(
    "CrowdFlow · 8 observed frames → 12 predicted frames · "
    "ETH / HOTEL / ZARA01 / ZARA02 / STUDENTS03"
)
