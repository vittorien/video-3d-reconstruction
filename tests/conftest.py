"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from reconstruction.features import tracks_from_scene
from reconstruction.synthetic import make_scene


@pytest.fixture(scope="session")
def scene():
    """A small, deterministic spinning-box scene."""
    return make_scene(num_frames=16, samples_per_face=8, seed=0)


@pytest.fixture(scope="session")
def clean_tracks(scene):
    """Noise-free ground-truth tracks for the scene."""
    return tracks_from_scene(scene, noise_px=0.0, seed=0)


@pytest.fixture(scope="session")
def noisy_tracks(scene):
    """Realistically-noisy tracks for the scene."""
    return tracks_from_scene(scene, noise_px=0.4, seed=1)


@pytest.fixture
def have_cv2():
    try:
        import cv2  # noqa: F401

        return True
    except Exception:
        return False
