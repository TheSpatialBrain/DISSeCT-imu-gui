"""Segments panel: placeholder, built in a later version."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class SegmentsPanel(QWidget):
    """The signals of the recording with the segment boundaries, the list of segments, and the features and cluster of the selected one."""

    title = "Segments"

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        label = QLabel(f"<b>{self.title}</b><br><br>{self.__doc__}<br><br><i>Coming soon.</i>")
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout = QVBoxLayout(self)
        layout.addWidget(label)
