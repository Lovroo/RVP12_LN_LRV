from abc import ABC, abstractmethod
import cv2
from functools import total_ordering
from itertools import cycle
from matej import Config
import numpy as np


class ScleraSegmenter(ABC):
	default_config = Config()

	def __init__(self, resize=None):
		self.cfg = self.default_config
		self.resize = resize

	def update_cfg(self, **kw):
		self.cfg += kw

	def detect(self, img):
		if self.resize is not None:
			orig_size = np.array(img.shape[1::-1])
			try:
				float(self.resize)
				new_size = tuple(map(int, map(round, orig_size * self.resize)))
			except TypeError:
				new_size = tuple(self.resize)
			img = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)

		detections = self._detect(img)

		if self.resize is not None:
			ratio = orig_size / new_size
			detections = [d * ratio for d in detections]

		return detections

	@abstractmethod
	def _detect(self, img):
		"""
		Detects eyes in image.
		If `supports_face_detection` is `True`, this should return a list of `FaceDetection`s, otherwise a list of `Detection`s.
		If `supports_confidence` is `False`, this just returns `None` for each confidence. Otherwise, it should return either a value in range [0, 1] or `None`.
		"""
