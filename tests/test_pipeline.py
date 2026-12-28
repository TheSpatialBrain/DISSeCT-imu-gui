"""Tests of the steps of the pipeline and of the example data, without Qt."""
import hashlib

import numpy as np
import pandas as pd
import pytest
from dissect import clustering as cl
from dissect.data_loading import COL_ACC_G, COL_QUAT

from dissect_gui import data, pipeline
from helpers import raw_recording


@pytest.fixture(scope="module")
def recording():
    return pipeline.estimate_attitude(raw_recording(), 300)


def test_recording_state(recording):
    assert pipeline.recording_state(recording) == ("ready", [])
    state, missing = pipeline.recording_state(raw_recording())
    assert state == "raw" and "qw" in missing
    state, missing = pipeline.recording_state(raw_recording().drop(columns="gz"))
    assert state == "missing" and "gz" in missing


def test_estimate_attitude(recording):
    assert all(c in recording.columns for c in COL_QUAT + COL_ACC_G)
    np.testing.assert_allclose(np.linalg.norm(recording[COL_ACC_G].values, axis=1), 1, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(recording[COL_QUAT].values, axis=1), 1, atol=1e-9)
    # At rest, flat: gravity along +z
    assert recording[COL_ACC_G].values[:300, 2].mean() > 0.99


def test_segment_and_features(recording):
    chpt, gamma = pipeline.segment(recording, n_points_chunk=3000, n_jobs=1)
    assert chpt[-1] == len(recording) and np.all(np.diff(chpt) >= 10) and gamma > 0
    # a given gamma is used as is
    same, g = pipeline.segment(recording, n_points_chunk=3000, gamma=gamma, n_jobs=1)
    np.testing.assert_array_equal(same, chpt) and g == gamma
    features = pipeline.compute_features(recording, chpt, 300, time_frequency=False, name="rec")
    assert features.shape == (len(chpt), 198)
    assert features.index[0] == f"rec-0000000-{chpt[0]:07d}"
    both = pipeline.compute_features(recording, chpt, 300, name="rec")
    assert both.shape == (len(chpt), 240) and "gx-2.5-5.0" in both.columns
    with pytest.raises(ValueError, match="at least one"):
        pipeline.compute_features(recording, chpt, 300, kinematic=False, time_frequency=False)


def fake_article(n=600, seed=0):
    """Features of a small 'article': three groups of segments."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 5, (3, 6))
    X = centers[rng.integers(0, 3, n)] + rng.normal(size=(n, 6))
    features = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    features["gyr_norm_mean"], features["gyr_energy"], features["duration"] = 100.0, 5000.0, 1.0
    features.iloc[:, 6:] += rng.normal(0, 1, (n, 3))
    return features


def test_assign_to_article(monkeypatch):
    features = fake_article()
    monkeypatch.setattr(cl, "N_COMPONENTS", 4)
    scaler = cl.fit_scaler(features)
    pca = cl.fit_pca(scaler.transform(features), n_components=4)
    gmm = cl.fit_gmm(pca.transform(scaler.transform(features)), n_clusters=3)
    P, cluster = cl.predict_clusters(gmm, pca.transform(scaler.transform(features)))
    table = P.assign(is_outlier=False, cluster=cluster)
    model = pipeline.ArticleModel(features, table)
    new = features.iloc[:50].copy()
    new.index = [f"new-{i}" for i in range(50)]
    summary, Z = pipeline.assign_to_article(new, model)
    assert list(summary.columns) == ["00", "01", "02", "is_outlier", "cluster"]
    assert list(summary.index) == list(new.index) and Z.shape == (50, 9)
    np.testing.assert_array_equal(summary.cluster.values, cluster[:50])
    with pytest.raises(ValueError, match="need all its 9 features"):
        pipeline.assign_to_article(new.drop(columns="f0"), model)


def test_fit_clusters_umap_and_save(recording, tmp_path):
    chpt, _ = pipeline.segment(recording, n_points_chunk=3000, n_jobs=1)
    features = pipeline.compute_features(recording, chpt, 300, name="rec")
    summary, Z = pipeline.fit_clusters(features, n_clusters=2)
    assert set(summary.cluster) <= {-1, 0, 1} and Z.shape[0] == len(features)
    summary = pipeline.add_umap(summary, Z)
    assert np.isfinite(summary[["umap1", "umap2"]].values).all()
    segments = pd.DataFrame({"iloc_end": chpt})
    written = pipeline.save_results(tmp_path / "out", segments, features, summary, {"sr": 300})
    assert sorted(p.name for p in written) == ["clusters.parquet", "features.parquet",
                                               "segments.parquet", "settings.json"]
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "out" / "features.parquet"), features)


def test_download_checks_the_md5(tmp_path, monkeypatch):
    source = tmp_path / "server"
    source.mkdir()
    (source / "small.parquet").write_bytes(b"x" * 3000)
    good = hashlib.md5(b"x" * 3000).hexdigest()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.delenv("DISSECT_DATA_DIR", raising=False)
    monkeypatch.setitem(data.FILES, "small", ("small.parquet", 3000, good))
    assert data.local_path("small") is None and data.missing_size(["small"]) == 3000
    seen = []
    path = data.download("small", progress=lambda r, t: seen.append((r, t)),
                         base_url=source.as_uri())
    assert path.read_bytes() == b"x" * 3000 and seen[-1] == (3000, 3000)
    assert data.local_path("small") == path and data.missing_size(["small"]) == 0
    monkeypatch.setitem(data.FILES, "small", ("small.parquet", 3000, "0" * 32))
    path.unlink()
    with pytest.raises(OSError, match="damaged"):
        data.download("small", base_url=source.as_uri())
    assert not path.exists() and not path.with_suffix(".parquet.part").exists()
