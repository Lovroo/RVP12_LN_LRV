from abc import ABCMeta
import numpy as np
import os

from PyQt5.QtWidgets import *
from PyQt5.QtGui import *
from PyQt5.QtCore import *
try:
	from PyQt5.QtCore import pyqtWrapperType
except ImportError:
	from sip import wrappertype as pyqtWrapperType


def set_lbl_number(lbl, x):
	lbl.setText(np.format_float_positional(x, precision=3, trim='-'))


class AbstractWidgetMeta(pyqtWrapperType, ABCMeta):
	pass


def set_background_colour(widget, colour):
	p = widget.palette()
	p.setColor(widget.backgroundRole(), colour)
	widget.setPalette(p)
	widget.setAutoFillBackground(True)


def clear_layout(layout):
	if layout is None:
		return
	while layout.count():
		item = layout.takeAt(0)
		widget = item.widget()
		if widget is not None:
			widget.deleteLater()
		else:
			clear_layout(item.layout())


def browse(parent, line_edit):
	init_dir = line_edit.text()
	while not os.path.exists(init_dir):
		init_dir = os.path.dirname(init_dir)
	f, _ = QFileDialog.getOpenFileName(parent, "Pretrained Model", init_dir, 'Pretrained Models (*.pth)')
	if f:
		line_edit.setText(f)


class MultiplierSlider(QSlider):
	valueChanged = pyqtSignal(float)

	def __init__(self, *args, step=1, **kw):
		super().__init__(*args, **kw)
		super().valueChanged.connect(lambda: self.valueChanged.emit(self.value()))
		self.mult = step
		self.setMinimum(0)
		self.setMaximum(100 * step)
		self.setSingleStep(step)
		self.setPageStep(10 * step)

	def value(self):
		return self._get(super().value())

	def setValue(self, value):
		return super().setValue(self._set(value))

	def minimum(self):
		return self._get(super().minimum())

	def setMinimum(self, value):
		return super().setMinimum(self._set(value))

	def maximum(self):
		return self._get(super().maximum())

	def setMaximum(self, value):
		return super().setMaximum(self._set(value))

	def singleStep(self):
		return self._get(super().singleStep())

	def setSingleStep(self, value):
		return super().setSingleStep(self._set(value))

	def pageStep(self):
		return self._get(super().pageStep())

	def setPageStep(self, value):
		return super().setPageStep(self._set(value))

	def tickInterval(self):
		return self._get(super().tickInterval())

	def setTickInterval(self, value):
		return super().setTickInterval(self._set(value))

	def _get(self, value):
		return value * self.mult

	def _set(self, value):
		return int(value / self.mult)


class FlowLayout(QLayout):
	def __init__(self, orientation=Qt.Horizontal, parent=None, margin=0, spacing=-1):
		super().__init__(parent)
		self.orientation = orientation

		if parent is not None:
			self.setContentsMargins(margin, margin, margin, margin)

		self.setSpacing(spacing)

		self.itemList = []

	def __del__(self):
		item = self.takeAt(0)
		while item:
			item = self.takeAt(0)

	def addItem(self, item):
		self.itemList.append(item)

	def count(self):
		return len(self.itemList)

	def itemAt(self, index):
		if index >= 0 and index < len(self.itemList):
			return self.itemList[index]

		return None

	def takeAt(self, index):
		if index >= 0 and index < len(self.itemList):
			return self.itemList.pop(index)

		return None

	def expandingDirections(self):
		return Qt.Orientations(Qt.Orientation(0))

	def hasHeightForWidth(self):
		return True

	def heightForWidth(self, width):
		return self.doLayout(QRect(0, 0, width, 0), True)

	def setGeometry(self, rect):
		super().setGeometry(rect)
		self.doLayout(rect, False)

	def sizeHint(self):
		return self.minimumSize()

	def minimumSize(self):
		size = QSize()

		for item in self.itemList:
			size = size.expandedTo(item.minimumSize())

		margin, _, _, _ = self.getContentsMargins()

		size += QSize(2 * margin, 2 * margin)
		return size

	def doLayout(self, rect, testOnly):
		x = rect.x()
		y = rect.y()
		lineHeight = columnWidth = heightForWidth = 0
		horizontal = self.orientation == Qt.Horizontal

		for item in self.itemList:
			wid = item.widget()
			spaceX = self.spacing() + wid.style().layoutSpacing(QSizePolicy.PushButton, QSizePolicy.PushButton, Qt.Horizontal)
			spaceY = self.spacing() + wid.style().layoutSpacing(QSizePolicy.PushButton, QSizePolicy.PushButton, Qt.Vertical)

			if horizontal:
				nextX = x + item.sizeHint().width() + spaceX
				if nextX - spaceX > rect.right() and lineHeight > 0:
					x = rect.x()
					y = y + lineHeight + spaceY
					nextX = x + item.sizeHint().width() + spaceX
					lineHeight = 0

				if not testOnly:
					item.setGeometry(QRect(QPoint(x, y), item.sizeHint()))

				x = nextX
				lineHeight = max(lineHeight, item.sizeHint().height())

			else:
				nextY = y + item.sizeHint().height() + spaceY
				if nextY - spaceY > rect.bottom() and columnWidth > 0:
					x = x + columnWidth + spaceX
					y = rect.y()
					nextY = y + item.sizeHint().height() + spaceY
					columnWidth = 0

				heightForWidth += item.sizeHint().height() + spaceY
				if not testOnly:
					item.setGeometry(QRect(QPoint(x, y), item.sizeHint()))

				y = nextY
				columnWidth = max(columnWidth, item.sizeHint().width())

		return y + lineHeight - rect.y() if horizontal else heightForWidth - rect.y()
