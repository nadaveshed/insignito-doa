"""
Part 1 — detection + tracking architecture (interfaces only).

Rationale: each pipeline stage is a narrow ABC so we can swap implementations
(hardware, algo, filter, tracker) without rewriting the loop. Post-processors
are a list of length 0..N. No detection/tracking logic lives here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

# --- type aliases -----------------------------------------------------------

# hardware.get() -> (n_channels, n_samples)
SensorFrame = NDArray[np.floating]
SourceLocation = tuple[float, float]  # (x, y)
Detections = Sequence[SourceLocation]
TrackId = int
TrackState = tuple[TrackId, SourceLocation]  # id + current position
Tracks = Sequence[TrackState]


# --- interfaces -------------------------------------------------------------


class DataGatherer(ABC):
    """Assumption: wraps hardware.get() -> np.ndarray (n_channels, n_samples)."""

    @abstractmethod
    def get(self) -> SensorFrame:
        ...


class MainAlgorithm(ABC):
    """Assumption: frame in -> list of (x, y) source locations out."""

    @abstractmethod
    def process(self, frame: SensorFrame) -> Detections:
        ...


class PostProcessor(ABC):
    """
    Assumption: optional stage between algo and tracker.
    The pipeline must accept 0, 1, or many of these.
    """

    @abstractmethod
    def process(self, detections: Detections) -> Detections:
        ...


class Tracker(ABC):
    """
    Assumption: each cycle receives new (x, y) detections and
    creates / updates object tracks over time.
    """

    @abstractmethod
    def update(self, detections: Detections) -> Tracks:
        ...


# --- system entry points ----------------------------------------------------


def run_once(
    gatherer: DataGatherer,
    algorithm: MainAlgorithm,
    tracker: Tracker,
    post_processors: Sequence[PostProcessor] = (),
) -> Tracks:
    """One cycle: gather -> algorithm -> post-processors (0..N) -> tracker."""
    detections = algorithm.process(gatherer.get())
    for pp in post_processors:
        detections = pp.process(detections)
    return tracker.update(detections)


def main(
    gatherer: DataGatherer,
    algorithm: MainAlgorithm,
    tracker: Tracker,
    post_processors: Sequence[PostProcessor] = (),
    cycles: int = 1,
) -> list[Tracks]:
    """
    Main function for the system.

    Runs `cycles` iterations of the pipeline above. Callers inject concrete
    implementations; this function only wires the stages together.
    """
    if cycles < 1:
        raise ValueError("cycles must be >= 1")
    return [
        run_once(gatherer, algorithm, tracker, post_processors)
        for _ in range(cycles)
    ]
