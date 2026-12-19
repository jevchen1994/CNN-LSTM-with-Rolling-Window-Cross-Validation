from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass(frozen=True)
class TemporalSplit:
    train_indices: np.ndarray
    validation_indices: np.ndarray


def walk_forward_splits(
    n_samples: int,
    train_size: int,
    validation_size: int,
    step_size: int,
    embargo_size: int = 0,
    expanding: bool = True,
) -> Iterator[TemporalSplit]:
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if train_size <= 0 or validation_size <= 0 or step_size <= 0:
        raise ValueError("train_size, validation_size, and step_size must be positive")
    if embargo_size < 0:
        raise ValueError("embargo_size cannot be negative")

    train_start = 0
    while True:
        train_end = train_start + train_size
        validation_start = train_end + embargo_size
        validation_end = validation_start + validation_size
        if validation_end > n_samples:
            break

        if expanding:
            train_indices = np.arange(0, train_end)
        else:
            train_indices = np.arange(train_start, train_end)

        yield TemporalSplit(
            train_indices=train_indices,
            validation_indices=np.arange(validation_start, validation_end),
        )
        train_start += step_size


def assert_no_temporal_overlap(split: TemporalSplit, embargo_size: int = 0) -> None:
    train_end = int(split.train_indices.max())
    validation_start = int(split.validation_indices.min())
    if validation_start <= train_end + embargo_size:
        raise AssertionError(
            "Validation begins before the train period and embargo have ended"
        )
