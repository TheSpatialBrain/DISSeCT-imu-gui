"""`dissect-gui --self-test`: check that the interface and the pipeline work.

Runs, without opening a window, what a bundled interface (see packaging/)
is most likely to miss: the pool of processes of the change point detection
and of the features, the wavelet transform, the clustering, the UMAP map
(Numba), saving, and the Qt window (offscreen). On two short synthetic
recordings: about a minute. Prints each step; the exit code is 0 if all
pass.
"""
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd


def synthetic_recording(seconds, sr=300, seed=0):
    """A head that alternates between still and moving periods, laid out as the
    EBRAINS files: a counter, the accelerometer, the gyroscope and quaternions."""
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    moving = (np.floor(t / 2) % 2 == 1)[:, None]
    gyr = rng.normal(0, 2, (n, 3)) + moving * 60 * np.sin(2 * np.pi * np.array([1.5, 3, 5]) * t[:, None])
    rotation = Rotation.from_euler("xy", [30, 30], degrees=True)
    steps = Rotation.from_rotvec(np.radians(gyr) / sr)
    quats = np.empty((n, 4))
    for i in range(n):
        quats[i] = rotation.as_quat()
        rotation = rotation * steps[i]
    g = Rotation.from_quat(quats).inv().apply([0, 0, 1.0])
    acc = g + rng.normal(0, 0.01, (n, 3)) + moving * 0.2 * np.sin(2 * np.pi * 4 * t)[:, None]
    table = pd.DataFrame(np.hstack([acc, gyr, quats]),
                         columns=["ax", "ay", "az", "gx", "gy", "gz", "qx", "qy", "qz", "qw"])
    table.insert(0, "counter", np.arange(n) + 1000)
    return table.drop(index=[300, 301])  # two lost samples, filled when read


def run(say=print):
    import warnings

    from dissect import batch

    # UMAP on 2 short recordings: a sparse graph, which sklearn warns about
    warnings.filterwarnings("ignore", message="Graph is not fully connected")

    from dissect_gui import pipeline
    from dissect_gui.app import versions

    say("Versions: " + ", ".join(f"{k} {v}" for k, v in versions().items()))
    say(f"Python {sys.version.split()[0]}, {os.cpu_count()} cores, frozen: "
        f"{getattr(sys, 'frozen', False)}")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "recordings"
        folder.mkdir()
        for seed in (0, 1):
            synthetic_recording(40, seed=seed).to_csv(folder / f"rat{seed}.csv", index=False)
        steps = []

        def step(name, f):
            t0 = time.time()
            out = f()
            steps.append(name)
            say(f"OK  {name} ({time.time() - t0:.1f} s)")
            return out

        result = step("Checks, segmentation and features in 2 processes", lambda: batch.process_folder(
            folder, "csv", sr=300, n_points_chunk=3000, n_jobs=2, verbose=False))
        features, segments = result["features"], result["segments"]
        assert result["recordings"].ok.all() and features.shape[1] == 240, features.shape
        summary, Z = step("Gaussian mixture", lambda: pipeline.fit_clusters(features, n_clusters=3))
        summary = step("UMAP map (Numba)", lambda: pipeline.add_umap(summary, Z))
        assert np.isfinite(summary[["umap1", "umap2"]].to_numpy()).all()
        step("Saving the results", lambda: pipeline.save_results(
            Path(tmp) / "results", result["recordings"], segments, features, summary, {}))

        def window():
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
            from PySide6.QtWidgets import QApplication

            from dissect_gui.app import MainWindow

            app = QApplication.instance() or QApplication([])
            w = MainWindow()
            w.project.set_recordings(result["recordings"], folder=str(folder), file_type="csv",
                                     read_options=result["read_options"])
            w.project.set_segments(segments, result["model"])
            w.project.set_features(features)
            w.project.set_clusters(summary)
            app.processEvents()
            assert w.panels[2].stats is not None
            w.close()

        step("Main window and panels (offscreen)", window)
    say(f"Self-test passed: {len(steps)} steps.")


def main():
    try:
        run()
    except Exception:  # noqa: BLE001 - reported, and the exit code says it failed
        traceback.print_exc()
        print("Self-test FAILED.")
        return 1
    return 0
