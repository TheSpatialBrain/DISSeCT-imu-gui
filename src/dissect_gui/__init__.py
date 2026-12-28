"""DISSeCT-imu-gui: a Qt desktop interface for DISSeCT.

The interface only calls the functions of `dissect` (DISSeCT-imu-python), so
that it computes exactly what the notebooks of DISSeCT-imu-python compute.

- `dissect_gui.project`: the data of a session (recording, segments,
  features, clusters), shared by the panels.
- `dissect_gui.panels`: the panels of the main window (pipeline, segments,
  clusters).
- `dissect_gui.app`: the main window, and `main()`, run by the `dissect-gui`
  command.
"""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("dissect-gui")
except PackageNotFoundError:  # not installed, e.g. imported from a source folder
    __version__ = "0.0.0"
