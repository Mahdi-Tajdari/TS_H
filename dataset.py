"""
dataset.py — EEG Dataset، preprocessing، و augmentation
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from config import (
    N_CHANNELS, N_CLASSES, SFREQ, SEQ_LEN, SEQ_LEN_DS,
    DOWNSAMPLE_FACTOR, SEED,
    NOISE_STD, AMP_SCALE_RANGE, TIME_SHIFT_MAX,
    FREQ_SHIFT_STD, USE_MIXUP, MIXUP_ALPHA,
    N_TRIALS_SYNTH, NOISE_LEVEL, T_SEC,
)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def bandpass_filter(data: np.ndarray, low: float = 4.0, high: float = 38.0,
                    sfreq: float = SFREQ) -> np.ndarray:
    """Bandpass filter for motor imagery (mu + beta rhythms)"""
    from scipy.signal import butter, sosfiltfilt
    nyq = sfreq / 2.0
    low = max(low / nyq, 1e-4)
    high = min(high / nyq, 0.999)
    sos = butter(5, [low, high], btype='band', output='sos')
    return sosfiltfilt(sos, data, axis=1).astype(np.float32)


def downsample(data: np.ndarray, factor: int = DOWNSAMPLE_FACTOR) -> np.ndarray:
    return data[:, ::factor, :]


def normalize_per_trial(data: np.ndarray) -> np.ndarray:
    mu = data.mean(axis=(1, 2), keepdims=True)
    std = data.std(axis=(1, 2), keepdims=True) + 1e-8
    return (data - mu) / std


def preprocess(data: np.ndarray, apply_bandpass: bool = True,
               apply_downsample: bool = True) -> np.ndarray:
    """Full preprocessing pipeline"""
    if apply_bandpass:
        data = bandpass_filter(data)
    if apply_downsample and data.shape[1] > SEQ_LEN_DS * 2:
        data = downsample(data)
    data = normalize_per_trial(data)
    return data


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

def augment_trial(x: torch.Tensor) -> torch.Tensor:
    """Augmentation پیشرفته برای real EEG"""
    # Gaussian noise
    x = x + torch.randn_like(x) * NOISE_STD

    # Amplitude scaling
    scale = torch.FloatTensor(1).uniform_(AMP_SCALE_RANGE[0], AMP_SCALE_RANGE[1]).item()
    x = x * scale

    # Time shift
    if TIME_SHIFT_MAX > 0:
        shift = torch.randint(-TIME_SHIFT_MAX, TIME_SHIFT_MAX + 1, (1,)).item()
        if shift != 0:
            if shift > 0:
                pad = torch.zeros(shift, x.shape[1], device=x.device)
                x = torch.cat([pad, x[:-shift]], dim=0)
            else:
                pad = torch.zeros(-shift, x.shape[1], device=x.device)
                x = torch.cat([x[-shift:], pad], dim=0)

    # Frequency jitter
    if FREQ_SHIFT_STD > 0 and torch.rand(1).item() < 0.6:
        t = torch.arange(x.shape[0], device=x.device, dtype=torch.float32).unsqueeze(1)
        phase = torch.randn(1).item() * FREQ_SHIFT_STD * 2 * np.pi
        x = x + 0.3 * x * torch.sin(phase * t / 8)

    return x


def mixup(data: torch.Tensor, labels: torch.Tensor, alpha: float = MIXUP_ALPHA):
    """Mixup augmentation"""
    if not USE_MIXUP or alpha <= 0 or len(data) < 2:
        return data, labels, None, None
    
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(len(data))
    data_mixed = lam * data + (1 - lam) * data[idx]
    labels_a, labels_b = labels, labels[idx]
    return data_mixed, labels_a, labels_b, lam


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class EEGDataset(Dataset):
    """
    EEG Dataset with optional augmentation
    """
    def __init__(self, data: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.data = torch.FloatTensor(data)
        self.labels = torch.LongTensor(labels)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        x = self.data[idx].clone()
        y = self.labels[idx]
        if self.augment:
            x = augment_trial(x)
        return x, y


# ---------------------------------------------------------------------------
# BCI Competition IV Dataset 2a
# ---------------------------------------------------------------------------

def load_bci2a(data_path: str, subject: int = 1, apply_preprocess: bool = True):
    """همان تابع قبلی شما — بدون تغییر عمده"""
    try:
        import mne
        mne.set_log_level('WARNING')
    except ImportError:
        raise ImportError("لطفاً MNE نصب کنید: pip install mne")

    import os

    MI_EVENTS = {769: 0, 770: 1, 771: 2, 772: 3}

    def _load_gdf(path: str):
        raw = mne.io.read_raw_gdf(path, preload=True, verbose=False)
        events, _ = mne.events_from_annotations(raw, verbose=False)
        picks = mne.pick_types(raw.info, eeg=True)[:N_CHANNELS]

        valid_events = [k for k in MI_EVENTS if k in np.unique(events[:, 2])]
        epochs = mne.Epochs(
            raw, events, event_id=valid_events,
            tmin=0.5, tmax=4.5,
            picks=picks, baseline=None,
            preload=True, verbose=False,
        )

        data = epochs.get_data().transpose(0, 2, 1).astype(np.float32)  # [N, T, C]
        labels = np.array([MI_EVENTS[e] for e in epochs.events[:, 2]], dtype=np.int64)
        return data, labels

    tr_data, tr_labels = _load_gdf(os.path.join(data_path, f"A0{subject}T.gdf"))
    ev_data, ev_labels = _load_gdf(os.path.join(data_path, f"A0{subject}E.gdf"))

    if apply_preprocess:
        tr_data = preprocess(tr_data)
        ev_data = preprocess(ev_data)

    return tr_data, tr_labels, ev_data, ev_labels


# ---------------------------------------------------------------------------
# Synthetic Data
# ---------------------------------------------------------------------------

def generate_synthetic_data(n_trials: int = N_TRIALS_SYNTH,
                            n_classes: int = N_CLASSES,
                            seq_len: int = SEQ_LEN,
                            n_channels: int = N_CHANNELS,
                            apply_preprocess: bool = True):
    """تولید داده مصنوعی"""
    rng = np.random.RandomState(SEED)
    t = np.linspace(0, T_SEC, seq_len)

    base_freqs = [8.0, 12.0, 20.0, 30.0]

    data, labels = [], []
    for i in range(n_trials):
        cls = i % n_classes
        f_base = base_freqs[cls]
        signal = np.zeros((seq_len, n_channels), dtype=np.float32)

        for c in range(n_channels):
            phase = rng.uniform(0, 2 * np.pi)
            amp = rng.uniform(0.8, 1.2)
            signal[:, c] += amp * np.sin(2 * np.pi * f_base * t + phase)
            signal[:, c] += 0.3 * np.sin(2 * np.pi * f_base * 2 * t + rng.uniform(0, 2*np.pi))
            signal[:, c] += rng.randn(seq_len) * NOISE_LEVEL

        data.append(signal)
        labels.append(cls)

    data = np.array(data, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)

    if apply_preprocess:
        data = preprocess(data, apply_bandpass=True, apply_downsample=True)

    return data, labels