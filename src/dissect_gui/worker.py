"""Running long steps in a background thread, so that the window stays responsive."""
import traceback

from PySide6.QtCore import QObject, QThread, Signal, Slot

from dissect_gui.pipeline import Cancelled


class Worker(QObject):
    """Runs `job(worker)` in a thread; the job reports through the worker.

    In the job: `worker.say(text)` writes to the log, `worker.busy()` shows a
    busy progress bar, `worker.bytes(received, total)` the progress of a
    download, and `worker.check()` raises Cancelled once Stop was pressed.
    """

    log = Signal(str)
    progress = Signal(int, int)  # value, maximum (0, 0: busy)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, job):
        super().__init__()
        self.job = job
        self.cancelled = False

    @Slot()
    def run(self):
        try:
            result = self.job(self)
        except Cancelled:
            self.failed.emit("Stopped.")
        except Exception as exc:  # noqa: BLE001 - any error is shown to the user, details in the log
            self.log.emit(traceback.format_exc())
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.done.emit(result)

    def cancel(self):
        self.cancelled = True

    def check(self):
        if self.cancelled:
            raise Cancelled()

    def say(self, text):
        self.check()
        self.log.emit(text)

    def busy(self):
        self.progress.emit(0, 0)

    def bytes(self, received, total):
        self.check()
        self.progress.emit(received // 1024, max(total // 1024, 1))


class _Relay(QObject):
    """Receives the worker's signals in the thread of the window.

    A signal connected to a plain Python function runs it in the thread that
    emits it; connected to the slots of an object of the window's thread, it
    is queued to that thread, where widgets may be changed.
    """

    def __init__(self, parent, on_done, on_failed, on_log, on_progress):
        super().__init__(parent)
        self._on = {"done": on_done, "failed": on_failed, "log": on_log, "progress": on_progress}

    @Slot(object)
    def done(self, result):
        self._on["done"](result)

    @Slot(str)
    def failed(self, message):
        self._on["failed"](message)

    @Slot(str)
    def log(self, text):
        self._on["log"](text)

    @Slot(int, int)
    def progress(self, value, maximum):
        self._on["progress"](value, maximum)


def start(job, parent, on_done, on_failed, on_log, on_progress):
    """Run a job in a new thread; return (thread, worker), kept by the caller.

    The callbacks run in the thread of `parent` (the window's).
    """
    thread = QThread(parent)
    worker = Worker(job)
    worker.moveToThread(thread)
    relay = _Relay(parent, on_done, on_failed, on_log, on_progress)
    thread.started.connect(worker.run)
    worker.log.connect(relay.log)
    worker.progress.connect(relay.progress)
    worker.done.connect(relay.done)
    worker.failed.connect(relay.failed)
    worker.done.connect(thread.quit)
    worker.failed.connect(thread.quit)
    thread.finished.connect(worker.deleteLater)
    thread.finished.connect(relay.deleteLater)
    thread.start()
    return thread, worker
