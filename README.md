# DISSeCT-imu-gui

A Qt desktop interface for [DISSeCT-imu-python](https://github.com/TheSpatialBrain/DISSeCT-imu-python), the Python implementation of DISSeCT ("Decomposition of Inertial Sequences by Segmentation and Clustering in Tandem", [Fayat et al., PLoS Biol 2025](https://doi.org/10.1371/journal.pbio.3003431)): run the pipeline on a recording, browse its segments, and explore their clusters, without writing code.

The interface only calls the functions of the `dissect` package, at a released version (currently 0.2.0): it computes exactly what the notebooks of DISSeCT-imu-python compute.

## Status

The interface is built in stages:

| Stage | Panel | Status |
|---|---|---|
| 1 | Main window, project, installation | done |
| 2 | **Pipeline**: open a recording (or the example data), run the segmentation, the features and the cluster assignment, save the results | to do |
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

## Updating

```bash
git pull
uv sync
```

## Tests

```bash
uv run pytest
```

The tests run without opening windows.

## Credits and license

DISSeCT was written by Romain Fayat (original Python implementation, [rfayat/DISSeCT](https://github.com/rfayat/DISSeCT)); this interface is maintained by [TheSpatialBrain](https://github.com/TheSpatialBrain). Released under the [MIT License](LICENSE). It uses [PySide6](https://doc.qt.io/qtforpython-6/) (Qt for Python, LGPL) and [pyqtgraph](https://www.pyqtgraph.org) (MIT).

If you use DISSeCT in a scientific publication, please cite Fayat et al., PLoS Biology, 2025.
