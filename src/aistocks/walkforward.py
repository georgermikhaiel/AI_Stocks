"""Expanding-window walk-forward splits over SESSIONS, with embargo.

Labels never cross a session boundary, so a 1-session embargo between train/validation/test removes
any overlap of label windows and also adjacent-day dependence at the boundary.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fold:
    train: np.ndarray  # session indices
    val: np.ndarray
    test: np.ndarray


def expanding_folds(n_sessions: int, initial: int, step: int, embargo: int = 1, val_frac: float = 0.2) -> list[Fold]:
    if initial <= 2 * embargo + 2 or step < 1:
        raise ValueError("initial too small or step < 1")
    folds = []
    start = initial
    while start < n_sessions:
        end = min(start + step, n_sessions)
        history = np.arange(0, start - embargo)  # sessions usable for fitting (embargo before test)
        n_val = max(1, int(round(val_frac * len(history))))
        val = history[-n_val:]
        train = history[: max(0, len(history) - n_val - embargo)]
        folds.append(Fold(train=train, val=val, test=np.arange(start, end)))
        start = end
    return folds
