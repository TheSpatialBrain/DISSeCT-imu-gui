"""Small synthetic recordings for the tests."""
import numpy as np
import pandas as pd
from dissect.data_loading import COL_ACC, COL_GYR


def raw_recording(seconds=40, sr=300, seed=0):
    """Accelerometer (g) and gyroscope (degrees/s) of a head that alternates
    between still and moving periods."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    moving = (np.floor(t / 2) % 2 == 1)[:, None]  # 2 s still, 2 s moving
    gyr = rng.normal(0, 2, (n, 3)) + moving * 150 * np.sin(2 * np.pi * np.array([1.5, 3, 5]) * t[:, None])
    acc = np.array([0, 0, 1.0]) + rng.normal(0, 0.01, (n, 3)) + moving * 0.2 * np.sin(2 * np.pi * 4 * t)[:, None]
    return pd.DataFrame(np.hstack([acc, gyr]), columns=COL_ACC + COL_GYR)
