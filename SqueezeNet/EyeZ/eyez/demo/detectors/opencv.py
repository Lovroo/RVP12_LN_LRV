from matej.config import Config
import numpy as np

import cv2

from . import EyeDetector, FaceDetection, Detection


class HaarCascade(EyeDetector):
	default_config = Config(
		f_confidence_threshold=4,
		f_scale_factor=1.2,
		f_min_neighbours=5,
		f_min_size=30,
		e_confidence_threshold=1.5,
		e_scale_factor=1.1,
		e_min_neighbours=3,
	)

	def __init__(self, *args, face_path='haarcascade_frontalface_default.xml', eye_path='haarcascade_eye.xml', **kw):
		super().__init__(*args, **kw)
		self.face_det = cv2.CascadeClassifier(str(face_path))
		self.eye_det = cv2.CascadeClassifier(str(eye_path))

	#TODO: Figure out how to get actual confidence in [0, 1]
	# Right now this multiplies the returned "confidences" with 0.1, which kind of works but sometimes returns values outside that range
	def _detect(self, img):
		gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
		faces, _, f_confidence = self.face_det.detectMultiScale3(
			gray,
			scaleFactor=self.cfg.f_scale_factor,
			minNeighbors=self.cfg.f_min_neighbours,
			minSize=(self.cfg.f_min_size, self.cfg.f_min_size),
			outputRejectLevels=True
		)

		detections = []
		for face, confidence in zip(faces, f_confidence):
			# Filter out low confidence detections
			if confidence < self.cfg.f_confidence_threshold:
				continue

			# Detect eyes
			x,y,w,h = face
			roi = gray[y:y+h, x:x+w]
			eyes, _, e_confidence = self.eye_det.detectMultiScale3(
				roi,
				scaleFactor=self.cfg.e_scale_factor,
				minNeighbors=self.cfg.e_min_neighbours,
				outputRejectLevels=True
			)

			# Keep at most two (highest scoring) eye detections per face
			# Add face coordinates to the eye coordinates
			eyes = sorted([
				Detection(*(np.array(eye) + (x, y, 0, 0)), .1 * c)
				for eye, c in zip(eyes, e_confidence)
				if c >= self.cfg.e_confidence_threshold
			])[:2]

			detections.append(FaceDetection(*face, .1 * confidence, *eyes))

		return detections
