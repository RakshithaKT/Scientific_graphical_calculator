"""PyQtGraph GUI: input (top-left), output (top-right), solution (bottom, full width)."""
from __future__ import annotations

import sys

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from backend.decider import Decider, Response
from backend.graphing_cal import GraphingCalculator

TITLE = "Scientific and graphing calculator"


class CalculatorWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.decider = Decider()
        self.setWindowTitle(TITLE)
        self.resize(1100, 750)

        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        outer = QtWidgets.QVBoxLayout(root)

        heading = QtWidgets.QLabel(TITLE)
        heading.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        heading.setStyleSheet("font-size: 22px; font-weight: bold; padding: 6px;")
        outer.addWidget(heading)

        # ---- input box (left) ------------------------------------------------
        self.input = QtWidgets.QPlainTextEdit()
        self.input.setPlaceholderText("Type a question, e.g.\n  plot y = x^2 - 4 and find its zeros\n"
                                      "  sin(30) + 2^3\n  integrate x^2 from 0 to 3")
        self.input.setStyleSheet("font-size: 16px;")
        self.button = QtWidgets.QPushButton("Calculate  (Ctrl+Enter)")
        self.button.clicked.connect(self.calculate)
        for combo in ("Ctrl+Return", "Ctrl+Enter"):
            QtGui.QShortcut(QtGui.QKeySequence(combo), self, self.calculate)
        self.angle_box = QtWidgets.QComboBox()
        for label, mode in (("Degrees (deg)", "deg"), ("Radians (rad)", "rad"), ("Gradians (grad)", "grad")):
            self.angle_box.addItem(label, mode)
        self.angle_box.setCurrentIndex(self.angle_box.findData(self.decider.angle_mode))
        self.angle_box.currentIndexChanged.connect(self.angle_changed)
        angle_row = QtWidgets.QHBoxLayout()
        angle_row.addWidget(QtWidgets.QLabel("Angle unit:"))
        angle_row.addWidget(self.angle_box, 1)
        left = self._box("Input", angle_row, self.input, self.button)

        # ---- output box (right): answer text + plot area ---------------------
        self.answer = QtWidgets.QLabel("Result appears here")
        self.answer.setWordWrap(True)
        self.answer.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.answer.setStyleSheet("font-size: 18px; padding: 4px;")
        self.answer.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
        self.plot_holder = QtWidgets.QVBoxLayout()
        self.plot = None
        right = self._box("Output", self.answer, self.plot_holder)

        # ---- solution box (bottom, spans both) --------------------------------
        self.solution = QtWidgets.QPlainTextEdit()
        self.solution.setReadOnly(True)
        self.solution.setStyleSheet("font-family: Consolas, monospace; font-size: 13px;")
        bottom = self._box("Solution", self.solution)

        top = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        top.addWidget(left); top.addWidget(right)
        top.setSizes([550, 550])
        main = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        main.addWidget(top); main.addWidget(bottom)
        main.setSizes([375, 375])
        outer.addWidget(main, 1)
        self.input.setFocus()

    @staticmethod
    def _box(title, *items):
        frame = QtWidgets.QGroupBox(title)
        lay = QtWidgets.QVBoxLayout(frame)
        for it in items:
            lay.addWidget(it) if isinstance(it, QtWidgets.QWidget) else lay.addLayout(it)
        return frame

    # ------------------------------------------------------------------------
    def angle_changed(self):
        self.decider.set_angle_mode(self.angle_box.currentData())
        if self.input.toPlainText().strip():          # redo the last question in the new unit
            self.calculate()

    def calculate(self):
        self.show_response(self.decider.process(self.input.toPlainText()))
        i = self.angle_box.findData(self.decider.angle_mode)     # a typed 'radians' etc. updates the box
        if i != self.angle_box.currentIndex():
            self.angle_box.blockSignals(True); self.angle_box.setCurrentIndex(i); self.angle_box.blockSignals(False)

    def show_response(self, r: Response):
        self.answer.setText(r.answer)
        self.answer.setStyleSheet("font-size: 18px; padding: 4px; color: %s;" % ("black" if r.ok else "#b00020"))
        self.solution.setPlainText("\n".join(f"{i}. {s}" if r.ok else s for i, s in enumerate(r.steps, 1)) if r.ok
                                   else "\n".join(r.steps))
        if self.plot is not None:                       # remove the previous plot
            self.plot_holder.removeWidget(self.plot)
            self.plot.deleteLater()
            self.plot = None
        if r.ok and r.curves:
            xmin, xmax, ymin, ymax = r.window
            g = GraphingCalculator(angle_mode=self.decider.angle_mode, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
            self.plot = g.to_widget(r.curves, equal_aspect=r.equal_aspect)
            self.plot_holder.addWidget(self.plot, 1)


def run():
    app = pg.mkQApp(TITLE)
    win = CalculatorWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(run())
