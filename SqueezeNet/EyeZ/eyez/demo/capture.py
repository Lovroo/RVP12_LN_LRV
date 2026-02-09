import cv2
import time


class VideoCapture:
	def __init__(self, camera=0, size=None, **kw):
		self.camera = camera
		self.capture = cv2.VideoCapture(self.camera)
		if size is not None:
			self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, min(size[0], self.width))
			self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, min(size[1], self.height))
		self._timeout = kw.get('init_timeout', 10)
	
	def init(self):
		end = time.time() + self._timeout
		while time.time() <= end:
			if self.capture.isOpened():
				return True
			time.sleep(.1)
		raise ValueError("Timeout")

	def cleanup(self):
		print("Cleaning up capture")
		self.capture.release()
		print("Cleanup done")

	def __enter__(self):
		self.init()
		return self

	def __exit__(self, *args, **kw):
		self.cleanup()

	def __getattr__(self, attr):
		return getattr(self.capture, attr)

	@property
	def max_fps(self):
		return self.capture.get(cv2.CAP_PROP_FPS)

	@property
	def width(self):
		return self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)

	@property
	def height(self):
		return self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)

	@property
	def size(self):
		return self.width, self.height
