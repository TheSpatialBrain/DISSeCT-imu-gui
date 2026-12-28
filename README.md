# DISSeCT-imu-gui

A Qt desktop interface for [DISSeCT-imu-python](https://github.com/TheSpatialBrain/DISSeCT-imu-python), the Python implementation of DISSeCT ("Decomposition of Inertial Sequences by Segmentation and Clustering in Tandem", [Fayat et al., PLoS Biol 2025](https://doi.org/10.1371/journal.pbio.3003431)): run the pipeline on a batch of recordings, browse their segments, and explore their clusters, without writing code.

The interface only calls the functions of the `dissect` package, at a released version (currently 0.3.0): it computes exactly what the notebooks of DISSeCT-imu-python compute.

## The panels

| Panel | What it does |
|---|---|
| **Pipeline** | a folder of recordings (or the example data), checked, segmented with one model, features, clusters, results saved |
| **Segments** | the table of the segments, filtered; the signals, tilt, features and 3D pose of the selected one; examples of a cluster |
| **Clusters** | the table of the clusters; the UMAP map (click a point to see its segment), the profile of a cluster, the time of each recording in each cluster, the transitions between clusters |

## Download

Each [release](https://github.com/TheSpatialBrain/DISSeCT-imu-gui/releases) has executables, ready to run, under *Assets*: nothing else to install (210 to 330 MB to download).

| System | File | To start it |
| --- | --- | --- |
| Windows (64-bit) | `DISSeCT-<version>-windows-x86_64.zip` | extract the folder, then run `DISSeCT.exe` in it |
| macOS, Apple silicon (M1 and later) | `DISSeCT-<version>-macos-arm64.zip` | extract `DISSeCT.app` (move it to *Applications* if you like), then open it |
| macOS, Intel | `DISSeCT-<version>-macos-x86_64.zip` | as above |
| Linux (x86-64; Ubuntu 22.04, Debian 12 or later) | `DISSeCT-<version>-linux-x86_64.tar.gz` | `tar -xzf` it, then run `DISSeCT/DISSeCT` |

The executables are not signed, so the first time:

- **macOS** says that the app "cannot be opened because the developer cannot be verified", or that it "is damaged": right-click (or Control-click) `DISSeCT.app`, choose *Open*, then *Open* again; or, in a terminal, `xattr -dr com.apple.quarantine DISSeCT.app`.
- **Windows** SmartScreen may say that it "protected your PC": click *More info*, then *Run anyway*.

The first UMAP map takes about a minute longer (Numba compiles it once, then keeps it in your cache folder). To check that an executable works on your computer: `dissect-gui --self-test` from a terminal, in the folder of the executables (on macOS, `DISSeCT.app/Contents/MacOS/dissect-gui --self-test`). How they are built: [`packaging/README.md`](packaging/README.md).

## Installation from the source code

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

The panel runs DISSeCT on a batch of recordings: all the files of a folder, segmented with one model and clustered together. The pipeline is that of DISSeCT-imu-python (`dissect.recordings`, `dissect.batch`, `dissect.clustering`); the panel sets its options, runs it in the background and saves the results.

1. **Recordings.** Choose the type of the files (CSV, text, Parquet or pickle), then *Choose a folder...*: the folder and its subfolders are searched for files of that type, and each one is checked. The table lists them, with the problem of each rejected file in red. *Example recording* opens the example recording of DISSeCT-imu-python (39 min), downloaded the first time (62 MB).

   Each file is a table with one row per sample and these columns:

   | Columns | Content | Accepted names |
   | --- | --- | --- |
   | time | time, in s (or the sampling rate given, see below) | `time`, `t`, `timestamp` |
   | `ax`, `ay`, `az` | acceleration, in g | |
   | `gx`, `gy`, `gz` | angular velocity, in degrees/s | `wx`, `wy`, `wz` |
   | `aGx`, `aGy`, `aGz` | gravitational acceleration, in g (or computed from the quaternions) | `ax_G`, `ay_G`, `az_G` |
   | `qw`, `qx`, `qy`, `qz` | attitude quaternions (optional), `qw` the scalar part | `quat_w`…, `quaternion_w`… |

   Names are matched loosely: upper or lower case, with or without `_`, `-` or `.` anywhere (`aG_x`, `AG-X`, `a_g_x` all work). Other columns are ignored. The attitude (gravitational acceleration, quaternions) must be estimated beforehand, with the calibration of your sensor: the interface does not estimate it. The residual acceleration is computed as acceleration minus gravitational acceleration.

   **Files without a time column**, such as those of the EBRAINS dataset of the article ([doi:10.25493/8ATR-V87](https://doi.org/10.25493/8ATR-V87)): tick *Files without a time column, sampled at* and give the sampling rate. The time is then built from a sample counter (`counter`, `count`, `sample_index`…), which shows the samples lost, or from the row number. **Missing samples** are filled, up to *Fill gaps of up to* in a row (5 by default): the signals are interpolated linearly, the quaternions along the shortest rotation. **At a longer gap**, the recording is split into parts (`<recording>-part1`, `-part2`…), checked and segmented separately; untick *Split a recording at a longer gap* to reject it instead. The table shows where the time of each recording comes from (*Time from*) and how many samples were filled.

   A recording is rejected if it cannot be read, lacks a column, has missing or non-numeric values, has a time that does not always increase, has a gravitational acceleration far from 1 g, has fewer than 3 minimal segments, has quaternions that are incomplete, not of unit norm (1 ± 0.001) or that disagree with its gravitational acceleration (median angle above 5°: the opposite rotation, or the scalar first, are caught this way), or has a sampling rate more than 1% away from the others'. Numbered quaternion names (`q0`…`q3`) are not accepted, since some tools put the scalar first and others last: rename them. A pickle must hold a DataFrame, a dict of columns or a structured array; reading a pickle can run code stored in it, so open only your own.

2. **Segmentation.** Kernel change point detection, with the parameters of notebook 01 (penalty 14, segments of at least 10 samples, chunks of 18,000 samples). One model segments all the recordings: the z-scores of the gravitational acceleration and angular velocity, and the bandwidth of the kernel (gamma, median heuristic on 10,000 samples drawn over all the recordings), are computed once over all the accepted recordings, as the article computed them once for all its data. On the example recording alone, this gives the article's gamma exactly. The first and last segments of each recording are cut by its limits, not by a change of behavior: they are kept in the table of segments, marked `edge`, but get no features and no cluster.
3. **Features.** The 198 kinematic and 42 time-frequency features of each segment (notebook 02). The 6 heading features (`azimuth_dispersion`, `azimuth_mux`, `azimuth_muy`, `azimuth_muz`, `azimuth3d_angle`, `azimuth3d_speed`) need the quaternions: they are computed only if every accepted recording has them, so that all the segments have the same features. The other 192 kinematic features need only the gravitational acceleration (the vertical angular velocity in the Earth frame is the angular velocity projected on the direction of gravity, equal to the one obtained with the quaternions).
4. **Clusters.**
   - *Clusters of the article* (default): the segments are put in the 48 clusters of the article. Its mixture is rebuilt from its summary table, in the space of the features computed (240, or 234 without the heading), and the segments are placed with its z-scores and PCA. Outliers are judged against the article's segments. This needs both groups of features, and downloads the article's features once (107 MB).
   - *A new mixture* fitted on all the segments of the batch, with the number of clusters of your choice. One recording has a few thousand segments: too few for 48 clusters in 30 dimensions to be reliable, a batch of recordings may be enough.
   - Optionally, the UMAP map of the segments (about a minute per 3,000 segments), for the Clusters panel.

*Run* runs the steps in the background: the log shows them as they go, and *Stop* stops after the current step. *Save the results...* writes, in a folder of your choice, `recordings.parquet` (the files and their checks), `segments.parquet` (recording, start and end of each segment, `edge`, and its position in the file: `row_start`, `row_end` and, with a counter, `counter_start`, `counter_end`), `features.parquet`, `clusters.parquet` (laid out as the article's summary table) and `settings.json` (the parameters, the segmentation model, and the versions of the software). Segments are named as in the article, `<recording>-<start>-<end>`, the recording being the path of its file in the folder, without extension.

**Parallel processing.** The change point detection is the long step. As in DISSeCT, each recording is cut into chunks processed in parallel; here the chunks of all the recordings share one pool of processes, so all the cores are busy whether the batch has one long recording or many short ones. Running several recordings at once, each with its own parallel chunks, would only make them compete for the same cores. The features are then computed one recording per process. *Processes* sets the number of cores used (all by default).

**Agreement with the article.** On the whole dataset of the article (notebook 06 of DISSeCT-imu-python), 47.8% of the article's segments have the same boundaries in the files, and 98.6% of those land in the same cluster. On the example recording, the segments whose boundaries are also the article's land in their article cluster 99.2% of the time with the 240 features, 98.5% with the 234 (without the heading). The rebuilt mixture itself accounts for most of the difference: on the article's own features, it gives back 99.2% of the clusters with 240 features, 98.3% with 234.

**Where the example data is kept.** In the cache folder of the interface (`~/.cache/dissect-gui/data` on Linux, `%LOCALAPPDATA%\dissect-gui\data` on Windows). If you have a clone of DISSeCT-imu-python, set the environment variable `DISSECT_DATA_DIR` to its `data` folder to use those files instead.

## The Segments panel

The segments of the last run of the Pipeline panel. On the left, their table: recording, rows, start and duration, cluster, outlier, edge; filtered by recording, cluster and duration (edge segments hidden unless *Edge segments* is ticked), sortable by any column. Select a segment, or step through the table with *Previous* and *Next*. On the right, the selected segment:

- **Signals**: the acceleration, angular velocity and gravitational acceleration of its recording, a few seconds around it (*Around the segment*), the segment shaded and the change points dashed. Pan and zoom with the mouse.
- **Tilt**: the path of the direction of gravity during the segment, on a 3D sphere and on a map of the sphere (as notebook 05 of DISSeCT-imu-python), with the heading if the recording has quaternions (from the gyroscope only, the heading drifts: compare segments, not recordings).
- **Features**: the features of the segment, filtered by name, with their percentile among all the segments of the batch.
- **Pose**: the 3D pose of the animal during the segment, from video, light to dark from start to end. *Pose folder...* chooses a folder of pose files: CSV or Parquet, with a `counter` column (the IMU counter at each video frame) and the coordinates of the keypoints (`snout_x`, `snout_y`, `snout_z`, ...), named after the recordings (`<recording>.csv`, or cut into pieces `<recording>-<anything>.csv`), such as the folder `data/3D_pose/by_chunks/` of the EBRAINS dataset of the article. The segments are linked to the video frames by the counter, so this needs recordings with a counter. *Example recording* (Pipeline panel) sets the pose of the example recording.
- **Cluster examples**: nine segments of a cluster, picked at random (*Other examples* for others), their angular velocity side by side; click one to select it.

The recordings are read in the background the first time a segment of theirs is shown; the last three are kept in memory, and all of them in a temporary folder (as Parquet), faster to read again.

**The example recording** is laid out as the files of the EBRAINS dataset (the file `20211222_AM-RF011-00.csv`): a counter and no time column. *Example recording* sets the sampling rate (300 Hz) itself; its 34 lost samples are filled.

## The Clusters panel

The clusters of the last run of the Pipeline panel (outliers as cluster -1). On the left, their table, sortable: segments, share and minutes of the time, median duration, mean head pitch and roll (of the mean direction of gravity of the segments) and the number of recordings they appear in. Select a cluster to highlight it; *Its segments* and *Examples* show it in the Segments panel. On the right:

- **Map**: the UMAP map of the segments, colored by cluster, mean head pitch or roll, duration or recording; the selected clusters highlighted. Hover over a point to see its segment, click it to open it in the Segments panel. If the run did not compute the map, *Compute the UMAP map* does, in the background (about a minute per 3,000 segments); it is then saved with the clusters.
- **Profile**: the features that set the selected cluster apart: their mean over its segments, in standard deviations of all the segments (z-score), the largest ones first (red: higher than the others, blue: lower).
- **By recording**: the share of the time of each recording spent in each cluster.
- **Transitions**: the probability that a segment of a cluster is followed by one of another cluster, within the recordings (outliers and edges interrupt the sequences).

## Updating

```bash
git pull
uv sync
```

**Versions.** Each release has a version number and a tag (`v0.1.0`, ...); [`CHANGELOG.md`](CHANGELOG.md) lists what changed, and *Help > About* gives the versions of the interface and of `dissect`. To use a given version, download it instead of the latest code: `git clone --depth 1 --branch v0.1.0 https://github.com/TheSpatialBrain/DISSeCT-imu-gui`, then `uv sync`. In an existing folder, `git fetch --tags` then `git checkout v0.1.0` (and `uv sync`) switch to it; `git checkout main` comes back to the latest code.

## Tests

```bash
uv run pytest
```

The tests run without opening windows. With `DISSECT_DATA_DIR` set (see above), one more test runs the whole pipeline on the example recording (about a minute).

## Credits and license

DISSeCT was written by Romain Fayat (original Python implementation, [rfayat/DISSeCT](https://github.com/rfayat/DISSeCT)); this interface is maintained by [TheSpatialBrain](https://github.com/TheSpatialBrain). Released under the [MIT License](LICENSE). It uses [PySide6](https://doc.qt.io/qtforpython-6/) (Qt for Python, LGPL) and [pyqtgraph](https://www.pyqtgraph.org) (MIT).

If you use DISSeCT in a scientific publication, please cite Fayat et al., PLoS Biology, 2025.
