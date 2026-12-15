import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from gnss_scale_calibration import estimate_scale


def test_scale_from_position_increments_recovers_known_value():
    times = np.arange(0.0, 10.01, 0.1)
    source = np.column_stack((
        0.3 * times,
        0.1 * np.sin(times),
        np.zeros(len(times)),
    ))
    scale = 4.2
    reference = scale * source + np.array([100.0, -20.0, 3.0])
    result = estimate_scale(source, reference, times)
    assert result["scale"] == pytest.approx(scale, rel=1e-9)
    assert result["log_scale"] == pytest.approx(np.log(scale), rel=1e-9)
    assert result["path_ratio"] == pytest.approx(scale, rel=1e-9)
    assert result["samples"] == len(times) - 1


def test_scale_estimation_rejects_degenerate_input():
    with pytest.raises(ValueError):
        estimate_scale(np.zeros((2, 3)), np.zeros((2, 3)), np.array([0.0, 0.1]))
