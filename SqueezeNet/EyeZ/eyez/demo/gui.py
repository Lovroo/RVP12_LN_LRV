from abc import ABC
from functools import partial
from matej.config import Config
import numpy as np
import time

from PyQt5.QtWidgets import *
from PyQt5.QtGui import *
from PyQt5.QtCore import *

from .capture import VideoCapture
from .pyqt_utils import *
from .detectors.opencv import HaarCascade
from .detectors.torch import RetinaFace
from eyez.utils import ROOT


class MainWindow(QMainWindow):
	def __init__(self, *args, **kw):
		super().__init__(*args, **kw)

		self.main_panel = QWidget()
		self.setCentralWidget(self.main_panel)
		layout = QVBoxLayout(self.main_panel)
		layout.setContentsMargins(0, 0, 0, 0)

		self.display = _Display(self)
		layout.addWidget(self.display, stretch=1)
		self.toolbar = _ToolBar(self)
		layout.addWidget(self.toolbar)

		self.setWindowTitle("Eye Detector")
		self.setWindowIcon(QIcon(str(ROOT/'resources/Detector.png')))

		self.reset_placement()
		self.display.timer.start()

	def reset_placement(self):
		g = QDesktopWidget().availableGeometry()
		self.resize(int(.6 * g.width()), int(.6 * g.height()))
		self.move(int(g.center().x() - self.width()/2), int(g.center().y() - self.height()/2))
		self.setMaximumSize(g.size())


class _Display(QWidget):
	eye_pen = QPen(Qt.blue, 2)
	face_pen = QPen(Qt.green)
	txt_pen = QPen(Qt.black)

	def __init__(self, *args, det_txt_alignment=Qt.AlignTop | Qt.AlignRight, **kw):
		super().__init__(*args, **kw)
		self._det_align = det_txt_alignment

		self.main = QLabel(self)
		self.detection_panel = _DetectionPanel(self)
		layout = QHBoxLayout(self)
		layout.addWidget(self.main)
		layout.addWidget(self.detection_panel)

		self.source = CaptureWorker()
		self._source_thread = QThread(self)
		self.source.moveToThread(self._source_thread)
		self._source_thread.started.connect(self.source.run)
		self._source_thread.finished.connect(self.source.deleteLater)
		self._source_thread.start()

		self.detector = None
		self._detector_thread = None
		self._cfg_panel = None

		self.timer = QTimer(self)
		self.timer.timeout.connect(self.update_detections)

	def set_detector(self, cfg_panel):
		if self._detector_thread and self._detector_thread.isRunning():
			self._detector_thread.quit()

		self.source.flip_chk = cfg_panel.flip_chk

		detector_type = cfg_panel.detector_type
		if detector_type is not None:
			self.parent().layout().setAlignment(self, Qt.AlignLeft)
			self.detector = DetectorWorker(detector_type, self.source, cfg_panel)
			self._detector_thread = QThread(self)
			self._cfg_panel = cfg_panel
			self.detector.moveToThread(self._detector_thread)

			self._detector_thread.started.connect(self.detector.run)
			self._detector_thread.finished.connect(self.detector.deleteLater)

			self._detector_thread.start()

		else:
			self.parent().layout().setAlignment(self, Qt.AlignCenter)
			clear_layout(self.detection_panel.layout())
			self.detection_panel.setMinimumWidth(0)
			self.detector = None

	def update_detections(self):
		if self.detector is None:
			frame = self.source.get_frame()
			detections = None
		else:
			frame, detections = self.detector.get_frame_with_detections()
			draw_faces = self.detector.supports_face_detection and self._cfg_panel.det_faces_chk.isChecked()
			display_confidence = self.detector.supports_confidence and self._cfg_panel.confidence_chk.isChecked()

		# Wait for stream to come (back) online
		if frame is None:
			self.spin(.5)
			return

		img = QImage(frame, *frame.shape[1::-1], QImage.Format_RGB888).rgbSwapped()
		pix = QPixmap.fromImage(img)

		# Draw detections
		if detections is not None:
			self.detection_panel.update_detections(pix, detections, draw_faces)

			paint = QPainter()
			paint.begin(pix)
			if self.detector.supports_face_detection:
				for face in detections:
					paint.setPen(self.eye_pen)
					for eye in face.eyes():
						self._paint_det(paint, eye, display_confidence)
					if draw_faces:
						paint.setPen(self.face_pen)
						self._paint_det(paint, face, display_confidence)
			else:
				paint.setPen(self.eye_pen)
				for eye in detections:
					paint.drawRect(*map(round, eye.rect))
			paint.end()

		self.main.setPixmap(pix)

	def _paint_det(self, painter, det, display_confidence=True):
		painter.drawRect(*map(round, det.rect))
		if display_confidence and det.confidence is not None:
			txt = str(f"{np.format_float_positional(100 * det.confidence, precision=2, trim='-')}%")
			rect = painter.drawText(*map(round, det.rect), self._det_align, txt)
			pen = painter.pen()
			painter.fillRect(rect, pen.color())
			painter.setPen(self.txt_pen)
			painter.drawText(rect, 0, txt)
			painter.setPen(pen)

	def spin(self, seconds):
		time_end = time.time() + seconds
		while time.time() < time_end:
			qApp.processEvents()


#TODO: Could just replace the FlowLayout with as many QVBoxLayouts as needed...
class _DetectionPanel(QWidget):
	def __init__(self, *args, eye_detections_per_column=8, spacing=4, **kw):
		super().__init__(*args, **kw)
		self.rows = eye_detections_per_column
		self._layout = FlowLayout(Qt.Vertical, self, spacing=spacing)
		self._eye_lbl_h = 0

	def update_detections(self, pix, detections, draw_faces):
		clear_layout(self._layout)

		if not detections:
			return

		# Faces + eyes (even if draw_faces is False, this will group eyes of each face together)
		try:
			for face in sorted(detections):
				eyes = face.eyes()

				panel = QWidget(self)
				hbox = QHBoxLayout(panel)
				hbox.setContentsMargins(0, 0, 0, 0)
				hbox.setSpacing(0)

				vbox = QVBoxLayout()
				vbox.setContentsMargins(0, 0, 0, 0)
				vbox.setSpacing(0)
				for eye in eyes:
					lbl = QLabel(self)
					lbl.setPixmap(pix.copy(*map(round, eye.rect)).scaledToHeight(self._eye_lbl_h))
					vbox.addWidget(lbl, alignment=Qt.AlignTop)

				if draw_faces:
					lbl = QLabel(self)
					lbl.setPixmap(pix.copy(*map(round, face.rect)).scaledToHeight(2 * self._eye_lbl_h))
					hbox.addWidget(lbl, alignment=Qt.AlignLeft)

				hbox.addLayout(vbox)
				self._layout.addWidget(panel)

		# Only eyes
		except AttributeError:
			pass

		self._update_dims(draw_faces)

	def _update_dims(self, draw_faces):
		cap_h = round(self.parent().source.capture.height)
		self.setMaximumHeight(cap_h)
		detector_type = self.parent()._cfg_panel.detector_type  #pylint: disable=protected-access

		# Set height of one eye detection image
		n_rows = self.rows // 2 if draw_faces else self.rows
		self._eye_lbl_h = h = (cap_h - (n_rows - 1) * self._layout.spacing()) // self.rows

		# Set the minimum width for the entire widget depending on the detector type and whether we're drawing faces
		n_cols = (len(self._layout) + n_rows - 1) // n_rows
		col_mult = max(n_cols, 1)
		col_width = {							# Minimum width of a single column for each detector type.
			None: (0, 0),						# The first value is without drawn faces, the second one with them.
			HaarCascade: (h, 3 * h),			# h=height of eye label (since column width can depend on it)
			RetinaFace: (2 * h, 6 * h)
		}
		self.setMinimumWidth(col_mult * col_width[detector_type][draw_faces])


class _ToolBar(QWidget):
	def __init__(self, *args, **kw):
		super().__init__(*args, **kw)

		self.det = _CFGStack(self)
		self.main = _MainToolbar(self)

		layout = QVBoxLayout(self)
		layout.setContentsMargins(0, 0, 0, 0)
		layout.addWidget(self.det)
		layout.addWidget(self.main)


class _MainToolbar(QWidget):
	def __init__(self, *args, **kw):
		super().__init__(*args, **kw)
		grid = QGridLayout(self)
		root = self.parent().parent()
		disp = root.display
		det_tb = self.parent().det

		# FPS
		self.fps_lbl1 = QLabel("FPS:")
		self.fps_sl = QSlider(Qt.Horizontal)
		self.fps_lbl2 = QLabel()

		self.fps_sl.valueChanged.connect(lambda val: self.fps_lbl2.setText(str(val)))
		self.fps_sl.valueChanged.connect(lambda val: disp.timer.setInterval(round(1000 / val)))

		self.fps_sl.setMinimum(1)
		self.fps_sl.rangeChanged.connect(lambda min, max: self.fps_sl.setValue(max))
		self.fps_sl.setMaximum(int(disp.source.capture.max_fps))

		fps_layout = QHBoxLayout()
		fps_layout.addWidget(self.fps_lbl1)
		fps_layout.addWidget(self.fps_sl)
		fps_layout.addWidget(self.fps_lbl2)
		grid.addLayout(fps_layout, 0, 0)

		# Detectors
		self.detector_lbl = QLabel("Detector:")
		self.detector_cmb = QComboBox()
		self.detector_cmb.addItems(det_tb.panels)

		self.detector_cmb.currentIndexChanged[str].connect(det_tb.setCurrentPanel)
		self.detector_cmb.currentIndexChanged[str].emit(self.detector_cmb.currentText())

		det_layout = QHBoxLayout()
		det_layout.addWidget(self.detector_lbl)
		det_layout.addWidget(self.detector_cmb)
		grid.addLayout(det_layout, 0, 1)


class _CFGStack(QStackedWidget):
	def __init__(self, *args, **kw):
		super().__init__(*args, **kw)
		self.root = self.parent().parent()

		self.panels = {
			"": _NonePanel(),
			"Haar Cascade": _HaarCascadeCFGPanel(),
			"RetinaFace": _RetinaFaceCFGPanel()
		}
		for det_panel in self.panels.values():
			self.addWidget(det_panel)

		self.currentChanged.connect(lambda: self.root.display.set_detector(self.currentWidget()))
		self.currentChanged.emit(self.currentIndex())

	def setCurrentPanel(self, name):
		self.setCurrentWidget(self.panels[name])

	def sizeHint(self):
		return self.currentWidget().sizeHint()

	def minimumSizeHint(self):
		return self.currentWidget().minimumSizeHint()


class _CFGPanel(QWidget, ABC, metaclass=AbstractWidgetMeta):
	cfg_changed = pyqtSignal(Config)

	def __init_subclass__(cls, detector_type=None, *args, **kw):
		super().__init_subclass__(*args, **kw)
		cls.detector_type = detector_type

	def __init__(self, *args, **kw):
		super().__init__(*args, **kw)
		self._layout = QHBoxLayout(self)

		self.static_args = []
		self.static_kw = {}

		chk_panel = QFrame()
		chk_panel.setFrameStyle(QFrame.Box | QFrame.Raised)
		chk_panel.setLineWidth(2)
		chk_panel.setLayout(QVBoxLayout())
		self.flip_chk = QCheckBox("Flip video")
		self.flip_chk.setChecked(True)
		chk_panel.layout().addWidget(self.flip_chk, alignment=Qt.AlignLeft)
		if self.detector_type:
			if self.detector_type.supports_face_detection:
				self.det_faces_chk = QCheckBox("Detect faces")
				self.det_faces_chk.setChecked(True)
				chk_panel.layout().addWidget(self.det_faces_chk, alignment=Qt.AlignLeft)
			if self.detector_type.supports_confidence:
				self.confidence_chk = QCheckBox("Display detector confidence")
				self.confidence_chk.setChecked(True)
				chk_panel.layout().addWidget(self.confidence_chk, alignment=Qt.AlignLeft)
		self._layout.addWidget(chk_panel)

	def get_cfg(self):
		return Config()


class _NonePanel(_CFGPanel):
	pass


class _HaarCascadeCFGPanel(_CFGPanel, detector_type=HaarCascade):
	def __init__(self, *args, **kw):
		super().__init__(*args, **kw)
		self.static_kw['face_path'] = ROOT/'resources/haarcascade_frontalface_default.xml'
		self.static_kw['eye_path'] = ROOT/'resources/haarcascade_eye.xml'
		# Appropriate reject level for eyes would be <20% (i.e. returned value 2 in detector), for faces can be more (40%?)

		self.sliders = {}
		names = {}

		k = 'f_confidence_threshold'
		self.sliders[k] = MultiplierSlider(Qt.Horizontal, step=.1)
		self.sliders[k].setMaximum(10)
		names[k] = "Confidence Threshold"

		k = 'f_scale_factor'
		self.sliders[k] = MultiplierSlider(Qt.Horizontal, step=.01)
		self.sliders[k].setMinimum(1.01)
		self.sliders[k].setMaximum(5)
		names[k] = "Scaledown Factor"

		k = 'f_min_neighbours'
		self.sliders[k] = MultiplierSlider(Qt.Horizontal)
		self.sliders[k].setMaximum(20)
		names[k] = "Minimum Neighbours"

		k = 'f_min_size'
		self.sliders[k] = MultiplierSlider(Qt.Horizontal)
		self.sliders[k].setMinimum(1)
		self.sliders[k].setMaximum(300)
		names[k] = "Minimum Size"

		k = 'e_confidence_threshold'
		self.sliders[k] = MultiplierSlider(Qt.Horizontal, step=.1)
		self.sliders[k].setMaximum(10)
		names[k] = "Confidence Threshold"

		k = 'e_scale_factor'
		self.sliders[k] = MultiplierSlider(Qt.Horizontal, step=.01)
		self.sliders[k].setMinimum(1.01)
		self.sliders[k].setMaximum(5)
		names[k] = "Scaledown Factor"

		k = 'e_min_neighbours'
		self.sliders[k] = MultiplierSlider(Qt.Horizontal)
		self.sliders[k].setMaximum(20)
		names[k] = "Minimum Neighbours"

		face_cfg_panel = QFrame()
		face_cfg_panel.setFrameStyle(QFrame.Box | QFrame.Raised)
		face_cfg_panel.setLineWidth(2)
		face_cfg_panel.setLayout(QGridLayout())
		face_cfg_panel.layout().addWidget(QLabel("Face"), 0, 0, 1, 3, Qt.AlignCenter)

		eye_cfg_panel = QFrame()
		eye_cfg_panel.setFrameStyle(QFrame.Box | QFrame.Raised)
		eye_cfg_panel.setLineWidth(2)
		eye_cfg_panel.setLayout(QGridLayout())
		eye_cfg_panel.layout().addWidget(QLabel("Eyes"), 0, 0, 1, 3, Qt.AlignCenter)

		for i, (key, sl) in enumerate(self.sliders.items()):
			lbl = QLabel(str(sl.value()))
			sl.valueChanged.connect(partial(set_lbl_number, lbl))
			sl.valueChanged.connect(partial(self.emit_cfg_changed, key))
			sl.setValue(self.detector_type.default_config[key])

			panel = face_cfg_panel if key[0] == 'f' else eye_cfg_panel
			row = i + 1 if key[0] == 'f' else i - 3
			panel.layout().addWidget(QLabel(names[key]), row, 0)
			panel.layout().addWidget(sl, row, 1)
			panel.layout().addWidget(lbl, row, 2)

		eye_cfg_panel.layout().setRowStretch(len(self.sliders) - 3, 1)
		self._layout.addWidget(face_cfg_panel)
		self._layout.addWidget(eye_cfg_panel)

		face_layout = QHBoxLayout()
		face_layout.setContentsMargins(0, 0, 0, 0)
		self.face_txt = QLineEdit(str(self.static_kw['face_path']))
		self.face_txt.textChanged.connect(lambda: self.static_kw.update(pretrained_path=self.face_txt.text()))
		self.face_btn = QPushButton("Browse")
		self.face_btn.clicked.connect(lambda: browse(self, self.face_txt))
		face_layout.addWidget(self.face_txt)
		face_layout.addWidget(self.face_btn)

		eye_layout = QHBoxLayout()
		eye_layout.setContentsMargins(0, 0, 0, 0)
		self.eye_txt = QLineEdit(str(self.static_kw['eye_path']))
		self.eye_txt.textChanged.connect(lambda: self.static_kw.update(pretrained_path=self.eye_txt.text()))
		self.eye_btn = QPushButton("Browse")
		self.eye_btn.clicked.connect(lambda: browse(self, self.eye_txt))
		eye_layout.addWidget(self.eye_txt)
		eye_layout.addWidget(self.eye_btn)

		self.ok_btn = QPushButton("OK")
		self.ok_btn.clicked.connect(lambda: self.parent().parent().parent().parent().display.set_detector(self))

		static_cfg_panel = QFrame()
		static_cfg_panel.setFrameStyle(QFrame.Box | QFrame.Raised)
		static_cfg_panel.setLineWidth(2)
		static_cfg_panel.setLayout(QVBoxLayout())
		static_cfg_panel.layout().addLayout(face_layout)
		static_cfg_panel.layout().addLayout(eye_layout)
		self._layout.addWidget(static_cfg_panel)

	def emit_cfg_changed(self, key=None):
		self.cfg_changed.emit(self.get_cfg() if key is None else Config(**{key: self.sliders[key].value()}))

	def get_cfg(self):
		return Config(**{key: sl.value() for key, sl in self.sliders.items()})


class _RetinaFaceCFGPanel(_CFGPanel, detector_type=RetinaFace):
	def __init__(self, *args, **kw):
		super().__init__(*args, **kw)
		self.static_kw['resize'] = .5
		self.static_kw['backbone'] = 'mobile'
		self.static_kw['pretrained_path'] = ROOT/'resources/mobilenet.pth'
		self.static_kw['gpu'] = True

		self.sliders = {}
		names = {}

		k = 'confidence_threshold'
		self.sliders[k] = MultiplierSlider(Qt.Horizontal, step=.01)
		names[k] = "Confidence Threshold"

		k = 'nms_threshold'
		self.sliders[k] = MultiplierSlider(Qt.Horizontal, step=.01)
		names[k] = "NMS Threshold"

		k = 'vis_threshold'
		self.sliders[k] = MultiplierSlider(Qt.Horizontal, step=.01)
		names[k] = "Visualisation Threshold"

		k = 'top_k'
		self.sliders[k] = MultiplierSlider(Qt.Horizontal, step=50)
		self.sliders[k].setMinimum(1)
		self.sliders[k].setMaximum(20_000)
		names[k] = "Top k"

		k = 'keep_top_k'
		self.sliders[k] = MultiplierSlider(Qt.Horizontal, step=10)
		self.sliders[k].setMinimum(1)
		self.sliders['top_k'].valueChanged.connect(self.sliders[k].setMaximum)
		names[k] = "Keep top k"

		dyn_cfg_panel = QFrame()
		dyn_cfg_panel.setFrameStyle(QFrame.Box | QFrame.Raised)
		dyn_cfg_panel.setLineWidth(2)
		dyn_cfg_panel.setLayout(QGridLayout())
		for i, (key, sl) in enumerate(self.sliders.items()):
			lbl = QLabel(str(sl.value()))
			sl.valueChanged.connect(partial(set_lbl_number, lbl))
			sl.valueChanged.connect(partial(self.emit_cfg_changed, key))
			sl.setValue(self.detector_type.default_config[key])

			dyn_cfg_panel.layout().addWidget(QLabel(names[key]), i, 0)
			dyn_cfg_panel.layout().addWidget(sl, i, 1)
			dyn_cfg_panel.layout().addWidget(lbl, i, 2)

		self._layout.addWidget(dyn_cfg_panel)

		self.gpu_chk = QCheckBox("GPU")
		self.gpu_chk.setChecked(self.static_kw['gpu'])
		self.gpu_chk.stateChanged.connect(lambda: self.static_kw.update(gpu=self.gpu_chk.isChecked()))

		backbone_grp = QWidget()
		backbone_grp.setLayout(QVBoxLayout())
		backbone_grp.layout().setContentsMargins(0, 0, 0, 0)
		self.backbone_rad1 = QRadioButton("MobileNet")
		self.backbone_rad1.setChecked(self.static_kw['backbone'] == 'mobile')
		self.backbone_rad1.toggled.connect(lambda: self.static_kw.update(backbone='mobile'))
		self.backbone_rad2 = QRadioButton("ResNet")
		self.backbone_rad2.setChecked(self.static_kw['backbone'] == 'resnet')
		self.backbone_rad2.toggled.connect(lambda: self.static_kw.update(backbone='resnet'))
		backbone_grp.layout().addWidget(self.backbone_rad1)
		backbone_grp.layout().addWidget(self.backbone_rad2)

		pretrained_layout = QHBoxLayout()
		pretrained_layout.setContentsMargins(0, 0, 0, 0)
		self.pretrained_txt = QLineEdit(str(self.static_kw['pretrained_path']))
		self.pretrained_txt.textChanged.connect(lambda: self.static_kw.update(pretrained_path=self.pretrained_txt.text()))
		self.pretrained_btn = QPushButton("Browse")
		self.pretrained_btn.clicked.connect(lambda: browse(self, self.pretrained_txt))
		pretrained_layout.addWidget(self.pretrained_txt)
		pretrained_layout.addWidget(self.pretrained_btn)

		self.ok_btn = QPushButton("OK")
		self.ok_btn.clicked.connect(lambda: self.parent().parent().parent().parent().display.set_detector(self))

		static_cfg_panel = QFrame()
		static_cfg_panel.setFrameStyle(QFrame.Box | QFrame.Raised)
		static_cfg_panel.setLineWidth(2)
		static_cfg_panel.setLayout(QVBoxLayout())
		static_cfg_panel.layout().addWidget(self.gpu_chk, alignment=Qt.AlignLeft)
		static_cfg_panel.layout().addWidget(backbone_grp, alignment=Qt.AlignLeft)
		static_cfg_panel.layout().addLayout(pretrained_layout)
		static_cfg_panel.layout().addWidget(self.ok_btn, alignment=Qt.AlignRight)
		self._layout.addWidget(static_cfg_panel)

	def emit_cfg_changed(self, key=None):
		self.cfg_changed.emit(self.get_cfg() if key is None else Config(**{key: self.sliders[key].value()}))

	def get_cfg(self):
		return Config(**{key: sl.value() for key, sl in self.sliders.items()})


class DetectorWorker(QObject):
	def __init__(self, detector_type, source, cfg_panel):
		super().__init__()
		self.detector_type = detector_type
		self.source = source
		self._cfg_panel = cfg_panel
		self.supports_face_detection = detector_type.supports_face_detection
		self.supports_confidence = detector_type.supports_confidence
		self.detector = None
		self._frame = None
		self._detections = None

	@pyqtSlot()
	def run(self):
		# Construct detector
		args = self._cfg_panel.static_args
		kw = self._cfg_panel.static_kw
		self.detector = self.detector_type(*args, **kw)

		# Wait for capture stream
		frame = self.source.get_frame()
		while frame is None:
			time.sleep(.5)
			frame = self.source.get_frame()

		while frame is not None:
			self.update_cfg(self._cfg_panel.get_cfg())
			self._detections = self.detector.detect(frame)
			self._frame = frame
			frame = self.source.get_frame()

	@pyqtSlot(dict)
	@pyqtSlot(Config)
	def update_cfg(self, cfg):
		self.detector.update_cfg(**cfg)

	def get_frame_with_detections(self):
		return self._frame, self._detections


class CaptureWorker(QObject):
	stream_ready = pyqtSignal()
	finished = pyqtSignal()
	frame_ready = pyqtSignal([], [np.ndarray])

	def __init__(self, capture=None, *args, **kw):
		super().__init__(*args, **kw)
		self.capture = capture if capture else VideoCapture()
		self.flip_chk = None
		self._frame = None

	@pyqtSlot()
	def run(self):
		with self.capture as cap:
			self.stream_ready.emit()

			while cap.isOpened():
				grabbed, frame = cap.read()
				if grabbed:
					self._frame = np.flip(frame, 1).copy() if self.flip_chk.isChecked() else frame
					self.frame_ready.emit()
					self.frame_ready[np.ndarray].emit(self._frame)
				else:
					self._frame = None

		self.finished.emit()

	def get_frame(self):
		return self._frame
