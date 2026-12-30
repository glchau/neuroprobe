"""Checkpoint-compatible PopT and the April 2026 Neuroprobe Lite input transforms."""

import re

import numpy as np
import torch
from scipy import signal
from torch import nn

from neuroprobe.config import SAMPLING_RATE
from .eval_utils import downsample, preprocess_stft, remove_line_noise

DEFAULT_PREPROCESS = {
    "type": "popt_notch-laplacian-stft_abs",
    "zscore": "global",
    "stft": {
        "nperseg": 512,
        "poverlap": 0.75,
        "window": "hann",
        "max_frequency": 150,
        "min_frequency": 0,
    },
    "projection": {"dim": 192, "method": "pca"},
}
DOWNSAMPLE = {"downsample_200": 200, "downsample_500": 500}
WAVEFORM_TYPES = ("none", "popt_notch", "remove_line_noise", "laplacian", *DOWNSAMPLE)
NOTCHES = [signal.iirnotch(hz, 30, fs=SAMPLING_RATE) for hz in range(60, 361, 60)]


def laplacian_indices(names):
    """Index contacts once so dropping isolated contacts also selects the right coordinates."""
    rows = []
    lookup = {name: i for i, name in enumerate(names)}
    for i, name in enumerate(names):
        match = re.fullmatch(r"(.+?)([0-9]+)", name)
        if match is None:
            raise ValueError(f"Expected a numbered contact, got {name!r}")
        stem, number = match.groups()
        adjacent = (f"{stem}{int(number)+1}", f"{stem}{int(number)-1}")
        neighbors = [lookup[key] for key in adjacent if key in lookup]
        if neighbors:
            # At an endpoint the reference is just the single neighbor.
            rows.append((i, neighbors[0], neighbors[-1]))
    if not rows:
        raise ValueError("No adjacent electrode contacts found")
    return np.asarray(rows).T


def preprocess_window(waveform, indices, params):
    """Return [channel, time, feature] for one window, before fold-level fitting."""
    x = waveform
    rate = SAMPLING_RATE
    for stage in params["type"].split("-"):
        if stage == "popt_notch":
            # Original causal filters reset for every 1 s window.
            x = x.astype(np.float64)
            for b, a in NOTCHES:
                x = signal.lfilter(b, a, x, axis=-1)
            x = x.astype(np.float32)
        elif stage == "remove_line_noise":
            x = remove_line_noise(x, fs=rate).astype(np.float32)
        elif stage in DOWNSAMPLE:
            rate = DOWNSAMPLE[stage]
            x = downsample(x, downsample_rate=rate)
        elif stage == "laplacian":
            center, left, right = indices
            x = x[center] - (x[left] + x[right]) * 0.5
        elif stage == "stft_abs":
            x = preprocess_stft(x, rate, stage, params)[0]
        elif stage not in ("none", "projection"):
            raise ValueError(f"Unsupported PopT stage {stage!r}. Use stft_abs for STFT.")
    if x.ndim == 2:
        x = x[..., None]
    if params["zscore"] == "per-window":
        # Normalize over time before any projection flattens the time axis.
        window = torch.from_numpy(x)
        mean = window.mean(dim=1, keepdim=True)
        std = window.std(dim=1, unbiased=False, keepdim=True)
        x = ((window - mean) / std.masked_fill(std == 0, 1)).numpy()
    return x


def validate_preprocess(params, input_dim):
    """Reject incompatible pipelines before loading recordings."""
    stages = params["type"].split("-")
    project = stages[-1] == "projection"
    if project:
        stages.pop()
    stft = stages.pop() if stages and stages[-1] == "stft_abs" else None
    if (
        set(stages).difference(WAVEFORM_TYPES)
        or len(set(stages)) != len(stages)
        or ("none" in stages and (len(stages) > 1 or stft))
    ):
        raise ValueError("Expected waveform stages followed by optional stft_abs and projection")
    rate = SAMPLING_RATE
    for stage in stages:
        if rate != SAMPLING_RATE and (stage in DOWNSAMPLE or stage == "popt_notch"):
            raise ValueError("Downsample once, after any popt_notch filter")
        rate = DOWNSAMPLE.get(stage, rate)
    width = rate
    if stft:
        cfg = params["stft"]
        if not 1 <= cfg["nperseg"] < 2 * rate or not 0 <= cfg["poverlap"] < 1:
            raise ValueError(f"Expected 1 <= nperseg < {2*rate} and 0 <= poverlap < 1")
        if not 0 <= cfg["min_frequency"] <= cfg["max_frequency"]:
            raise ValueError("Expected 0 <= min_frequency <= max_frequency")
        # Probe the actual frequency mask and centering before loading any recording.
        width = preprocess_stft(np.zeros((1, rate), np.float32), rate, stft, params).size
        if not width:
            raise ValueError("The selected frequency range contains no STFT bins")
    if project:
        dim = params["projection"]["dim"]
        if dim < 1 or (params["projection"]["method"] == "pca" and dim > width):
            raise ValueError(f"Expected positive projection.dim (PCA maximum {width})")
        width = dim
    if width != input_dim:
        raise ValueError(
            f"Preprocessing produces {width} features per electrode, checkpoint expects {input_dim}"
        )


def fit_statistics(train, cross_subject):
    """Fit population moments to training data [sample, channel, time, feature]."""
    # Merge one window at a time in float64 like the original runner. Keep
    # [1,time,Hz] for cross-subject or [channel,1,Hz] otherwise.
    axis = 0 if cross_subject else 1
    mean, m2 = 0.0, 0.0
    n = train.shape[axis + 1]
    for i, window in enumerate(train, 1):
        x = window.astype(np.float64)
        local = x.mean(axis=axis, keepdims=True)
        delta = local - mean
        mean += delta * (1.0 / i)
        m2 += ((x - local) ** 2).sum(axis=axis, keepdims=True) + delta**2 * ((i - 1) * n / i)
    # The original fit-state round trip stored the summed squares as float32.
    std = np.sqrt(m2.astype(np.float32).astype(np.float64) / (len(train) * n))
    return mean.astype(np.float32), np.maximum(std, 1e-8).astype(np.float32)


class _Layer(nn.TransformerEncoderLayer):
    def forward(self, x, mask):
        # Use the historical attention path (per-head weights requested).
        attention, _ = self.self_attn(x, x, x, key_padding_mask=mask, average_attn_weights=False)
        x = self.norm1(x + self.dropout1(attention))
        hidden = self.dropout(self.activation(self.linear1(x)))
        return self.norm2(x + self.dropout2(self.linear2(hidden)))


class PopT(nn.Module):
    """One flattened token per channel, plus an all-ones CLS."""

    def __init__(self, weights):
        super().__init__()
        self.input_encoding = nn.Module()
        input_dim = weights["input_encoding.in_proj.weight"].shape[1]
        self.input_encoding.in_proj = nn.Linear(input_dim, 512)
        self.input_encoding.positional_encoding = nn.Module()
        self.input_encoding.positional_encoding.register_buffer("pe", torch.empty(1, 5000, 128))
        self.input_encoding.layer_norm = nn.LayerNorm(512)
        self.input_encoding.dropout = nn.Dropout(0.1)
        self.transformer_encoder = nn.TransformerEncoder(
            _Layer(512, 8, 2048, dropout=0.1, activation="gelu"),
            num_layers=6,
            enable_nested_tensor=False,
        )
        # Strict load before adding the fresh binary head.
        self.load_state_dict(weights)
        self.classification_head = nn.Linear(512, 2)

    def forward(self, features, lip):
        batch, channels = features.shape[:2]
        cls = features.new_ones(batch, 1, self.input_encoding.in_proj.in_features)
        tokens = torch.cat((cls, features.flatten(2)), dim=1)
        # All windows in a split share a montage. Sequence ID and all four
        # components of the CLS position are zero. Preserve legacy truncation.
        positions = nn.functional.pad(lip.long(), (0, 1, 1, 0))
        enc = self.input_encoding
        pos = enc.positional_encoding.pe[0, positions].flatten(1)
        x = enc.dropout(enc.layer_norm(enc.in_proj(tokens) + pos))
        mask = torch.zeros(batch, channels + 1, dtype=torch.bool, device=x.device)
        x = x.transpose(0, 1)
        for layer in self.transformer_encoder.layers:
            x = layer(x, mask)
        return self.classification_head(x[0])
