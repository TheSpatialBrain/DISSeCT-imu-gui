"""The main window, and `main()`, run by the `dissect-gui` command."""
import sys
from importlib.metadata import PackageNotFoundError, version

from PySide6 import __version__ as pyside_version
from PySide6.QtCore import qVersion
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox, QTabWidget

from dissect_gui import __version__
from dissect_gui.panels import ClustersPanel, PipelinePanel, SegmentsPanel
from dissect_gui.project import Project

APP_NAME = "DISSeCT"


def versions():
    """Versions of the interface, of dissect and of Qt."""
    try:
        dissect_version = version("dissect")
    except PackageNotFoundError:
        dissect_version = "not installed"
    return {"dissect-gui": __version__, "dissect": dissect_version,
            "PySide6": pyside_version, "Qt": qVersion()}


class MainWindow(QMainWindow):
    """One tab per panel, all sharing the same project."""

    def __init__(self, project=None):
        super().__init__()
        self.project = project or Project(self)
        self.setWindowTitle(APP_NAME)
        self.resize(1200, 800)

        self.tabs = QTabWidget()
        self.panels = [PipelinePanel(self.project), SegmentsPanel(self.project),
                       ClustersPanel(self.project)]
        for panel in self.panels:
            self.tabs.addTab(panel, panel.title)
        self.setCentralWidget(self.tabs)
        segments, clusters = self.panels[1], self.panels[2]
        clusters.segment_chosen.connect(lambda wid: (self.tabs.setCurrentWidget(segments),
                                                     segments.select(wid)))
        clusters.cluster_chosen.connect(lambda c, ex: (self.tabs.setCurrentWidget(segments),
                                                       segments.show_cluster(c, ex)))

        file_menu = self.menuBar().addMenu("&File")
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)
        help_menu = self.menuBar().addMenu("&Help")
        about_action = QAction("&About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

        for signal in (self.project.recordings_changed, self.project.segments_changed,
                       self.project.features_changed, self.project.clusters_changed):
            signal.connect(self.update_status)
        self.update_status()

    def update_status(self):
        self.statusBar().showMessage(self.project.status())

    def about_text(self):
        lines = "<br>".join(f"{name} {v}" for name, v in versions().items())
        return (f"<b>{APP_NAME}</b>: Decomposition of Inertial Sequences by Segmentation "
                "and Clustering in Tandem.<br><br>"
                "Desktop interface for DISSeCT-imu-python "
                "(Fayat et al., PLoS Biology, 2025).<br><br>" + lines)

    def show_about(self):
        QMessageBox.about(self, f"About {APP_NAME}", self.about_text())


def main(argv=None):
    """Start the interface; return its exit code.

    `--version`: print the versions and exit; `--self-test`: check the
    pipeline and the window without opening it (see dissect_gui.selftest).
    """
    import multiprocessing

    multiprocessing.freeze_support()  # the processes of the pool, in a bundled interface
    args = sys.argv[1:] if argv is None else list(argv)[1:]
    if "--version" in args:
        print(", ".join(f"{k} {v}" for k, v in versions().items()))
        return 0
    if "--self-test" in args:
        from dissect_gui import selftest

        return selftest.main()
    app = QApplication.instance() or QApplication(sys.argv if argv is None else argv)
    app.setApplicationName(APP_NAME)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
