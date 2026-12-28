# DISSeCT-imu-gui

A Qt desktop interface for [DISSeCT-imu-python](https://github.com/TheSpatialBrain/DISSeCT-imu-python), the Python implementation of DISSeCT ("Decomposition of Inertial Sequences by Segmentation and Clustering in Tandem", [Fayat et al., PLoS Biol 2025](https://doi.org/10.1371/journal.pbio.3003431)): run the pipeline on a recording, browse its segments, and explore their clusters, without writing code.

The interface only calls the functions of the `dissect` package, at a released version (currently 0.2.0): it computes exactly what the notebooks of DISSeCT-imu-python compute.

## Status

The interface is built in stages:

| Stage | Panel | Status |
|---|---|---|
| 1 | Main window, project, installation | done |
| 2 | **Pipeline**: open a recording (or the example data), run the segmentation, the features and the cluster assignment, save the results | done |
| 3 | **Segments**: the signals with the segment boundaries, the list of segments, the features and cluster of the selected one | to do |
| 4 | **Clusters**: the UMAP map of the segments by cluster; click a point to see its segment | to do |

## Installation

You need [git](https://git-scm.com) and [uv](https://docs.astral.sh/uv/getting-started/installation/), as for DISSeCT-imu-python. In a terminal:

```bash
git clone https://github.com/TheSpatialBrain/DISSeCT-imu-gui
cd DISSeCT-imu-gui
uv sync
```

`uv sync` installs Python 3.13 if needed, then the interface and what it needs into the folder `.venv`: `dissect` (from DISSeCT-imu-python, at the version set in `pyproject.toml`), IMU-analysis, Qt (PySide6) and pyqtgraph. This takes a few minutes the first time.

## Starting the interface

From the `DISSeCT-imu-gui` folder:

```bash
uv run dissect-gui
```

## The Pipeline panel

1. **Recording.** *Open a file...* reads a Parquet or CSV file with one row per sample. It needs either the preprocessed columns of DISSeCT (`ax_G`…, `ax_R`…, `gx`…, `qx`…`qw`, as in its example data), or only the accelerometer (`ax`, `ay`, `az`, in g) and the gyroscope (`gx`, `gy`, `gz`, in degrees/s, aligned to the head frame, offsets removed). In the second case, the attitude is estimated first, with the EKF of IMU-analysis, as in notebook 00. *Example recording* opens the example recording of DISSeCT-imu-python (39 min), downloaded the first time (62 MB).
2. **Segmentation.** Kernel change point detection, with the parameters of notebook 01 (penalty 14, segments of at least 10 samples, chunks of 18,000 samples, bandwidth estimated). For the example recording, the segmentation of the article can be used instead.
3. **Features.** The 198 kinematic and 42 time-frequency features of each segment (notebook 02).
4. **Clusters.**
   - *Clusters of the article* (default): the segments are put in the 48 clusters of the article. Its mixture is rebuilt from its summary table, and the segments are placed with its z-scores and PCA. Outliers are judged against the article's segments. This needs both groups of features, and downloads the article's features once (107 MB).
   - *A new mixture* fitted on the segments of this recording, with the number of clusters of your choice. One recording has a few thousand segments: too few for 48 clusters in 30 dimensions to be reliable.
   - Optionally, the UMAP map of the segments (about a minute), for the Clusters panel.

*Run* runs the steps in the background: the log shows them as they go, and *Stop* stops after the current step. *Save the results...* writes, in a folder of your choice, `segments.parquet` (start and end of each segment), `features.parquet`, `clusters.parquet` (laid out as the article's summary table) and `settings.json` (the parameters, and the versions of the software).

On the example recording, with the segmentation of the article, 99.1% of the segments land in their cluster of the article. Most of the difference comes from the rebuilt mixture itself, which gives 99.2% on the article's own features, and a little from the gyroscope zero crossings, which DISSeCT-imu-python now counts in both directions (see its README).

**Where the example data is kept.** In the cache folder of the interface (`~/.cache/dissect-gui/data` on Linux, `%LOCALAPPDATA%\dissect-gui\data` on Windows). If you have a clone of DISSeCT-imu-python, set the environment variable `DISSECT_DATA_DIR` to its `data` folder to use those files instead.

## Updating

```bash
git pull
uv sync
```

## Tests

```bash
uv run pytest
```

The tests run without opening windows. With `DISSECT_DATA_DIR` set (see above), one more test runs the whole pipeline on the example recording (about a minute).

## Credits and license

DISSeCT was written by Romain Fayat (original Python implementation, [rfayat/DISSeCT](https://github.com/rfayat/DISSeCT)); this interface is maintained by [TheSpatialBrain](https://github.com/TheSpatialBrain). Released under the [MIT License](LICENSE). It uses [PySide6](https://doc.qt.io/qtforpython-6/) (Qt for Python, LGPL) and [pyqtgraph](https://www.pyqtgraph.org) (MIT).

If you use DISSeCT in a scientific publication, please cite Fayat et al., PLoS Biology, 2025.
