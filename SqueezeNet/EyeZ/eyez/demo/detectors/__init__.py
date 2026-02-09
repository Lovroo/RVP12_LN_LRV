from abc import ABC, abstractmethod
import cv2
from functools import total_ordering
from itertools import cycle
from matej.config import Config
import numpy as np


class EyeDetector(ABC):
	default_config = Config()

	def __init__(self, resize=None):
		self.cfg = self.default_config
		self.resize = resize

	@classmethod
	def __init_subclass__(cls, two_step=True, returns_confidence=True, *args, **kw):
		super().__init_subclass__(*args, **kw)
		cls.supports_face_detection = two_step
		cls.supports_confidence = returns_confidence

	def update_cfg(self, **kw):
		self.cfg |= kw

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


@total_ordering
class Detection:
	def __init__(self, x, y, width, height, confidence=None):
		self.x = x
		self.y = y
		self.w = width
		self.h = height
		self.confidence = confidence

	def clamp(self, x, y, w, h):
		if self.x < x:
			self.w -= x - self.x
			self.x = x
		if self.y < y:
			self.h -= y - self.y
			self.y = y
		if self.x + self.w > x + w:
			self.w -= self.x + self.w - x - w
		if self.y + self.h > y + h:
			self.h -= self.y + self.h - y - h
		return self

	@property
	def width(self):
		return self.w

	@width.setter
	def width(self, val):
		self.w = val

	@property
	def height(self):
		return self.h

	@height.setter
	def height(self, val):
		self.h = val

	@property
	def c(self):
		return self.confidence

	@c.setter
	def c(self, val):
		self.confidence = val

	@property
	def rect(self):
		return self.x, self.y, self.w, self.h

	@rect.setter
	def rect(self, val):
		self.x, self.y, self.w, self.h = val

	def __eq__(self, other):
		if isinstance(other, Detection):
			return self.rect == other.rect
		return NotImplemented

	def __lt__(self, other):
		if isinstance(other, Detection):
			return self.rect < other.rect
		return NotImplemented

	def __mul__(self, other):
		try:
			rect = (r * o for r, o in zip(self.rect, cycle(other)))
		except TypeError:
			try:
				float(other)
			except ValueError:
				return NotImplemented
			return self * [other]
		return Detection(*rect, self.c)
	__rmul__ = __mul__

	def __imul__(self, other):
		try:
			self.rect = (r * o for r, o in zip(self.rect, cycle(other)))
		except TypeError:
			try:
				float(other)
			except ValueError:
				return NotImplemented
			self *= [other]
		return self

	def __repr__(self):
		return f"Detection({self.rect!r}, {self.confidence!r})"

	def __str__(self):
		return f"Detection: {{{self.rect}, Confidence: {self.confidence}}}"


@total_ordering
class FaceDetection(Detection):
	def __init__(self, x, y, width, height, confidence=None, eye1=None, eye2=None, autosort_eyes=True):
		super().__init__(x, y, width, height, confidence)

		if not autosort_eyes:
			self._e1, self._e2 = eye1, eye2
		elif eye1 is not None and eye2 is not None:
			self._e1, self._e2 = sorted((eye1, eye2))
		elif eye1 is None and eye2 is None:
			self._e1, self._e2 = None, None
		else:
			self._e1 = eye1 if eye1 is not None else eye2
			self._e2 = None

	def eyes(self):
		return [e for e in (self._e1, self._e2) if e is not None]

	@property
	def right_eye(self):
		return self._e1

	@property
	def left_eye(self):
		return self._e2

	def __eq__(self, other):
		if isinstance(other, FaceDetection):
			return self.rect == other.rect and self.eyes() == other.eyes()
		return NotImplemented

	def __lt__(self, other):
		if isinstance(other, FaceDetection):
			return self.rect < other.rect or self.rect == other.rect and self.eyes() < other.eyes()
		return NotImplemented

	def __mul__(self, other):
		rect = super().__mul__(other).rect
		e1 = self._e1 * other if self._e1 is not None else None
		e2 = self._e2 * other if self._e2 is not None else None
		return FaceDetection(*rect, self.c, e1, e2, False)
	__rmul__ = __mul__

	def __imul__(self, other):
		super().__imul__(other)
		self._e1 *= other
		self._e2 *= other
		return self

	def __repr__(self):
		return f"FaceDetection({self.rect!r}, {self.confidence!r}, {self.eyes()!r})"

	def __str__(self):
		return f"FaceDetection: {{{self.rect}, Confidence: {self.confidence}, Eyes: {self.eyes()}}}"
