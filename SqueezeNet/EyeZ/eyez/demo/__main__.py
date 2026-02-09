#!/usr/bin/env python3

import signal
import sys

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

from .gui import MainWindow


app = QApplication(sys.argv)
w = MainWindow()
w.show()


def sigint_handler(*args):
	sys.stderr.write("\r")
	app.quit()


# Fix for Ctrl+C
signal.signal(signal.SIGINT, sigint_handler)
timer = QTimer()
timer.timeout.connect(lambda: None)
timer.start(100)

sys.exit(app.exec_())
