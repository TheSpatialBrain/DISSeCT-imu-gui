"""Pipeline panel: placeholder, built in a later version."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class PipelinePanel(QWidget):
    """Open a recording (or the example data), then run the segmentation, the features and the clustering, and save the results."""

    title = "Pipeline"

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        label = QLabel(f"<b>{self.title}</b><br><br>{self.__doc__}<br><br><i>Coming soon.</i>")
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout = QVBoxLayout(self)
        layout.addWidget(label)
