from matej import working_dir
from matej.config import Config
import numpy as np
import os
import sys

import torch

from eyez.utils import ROOT
from . import EyeDetector, Detection, FaceDetection

# RetinaFace
sys.path.append(str(ROOT/'external/RetinaFace'))
from data import cfg_mnet, cfg_re50
from layers.functions.prior_box import PriorBox
import models.retinaface
from utils.box_utils import decode, decode_landm
from utils.nms.py_cpu_nms import py_cpu_nms
weights = ROOT/'external/RetinaFace/weights/mobilenetV1X0.25_pretrain.tar'
if not weights.is_file():
	from matej import GoogleDriveDownloader as gdd
	gdd.download_file_from_google_drive('1q36RaTZnpHVl4vRuNypoEMVWiiwCqhuD', weights)


torch.set_grad_enabled(False)


class RetinaFace(EyeDetector):
	default_config = Config(
		confidence_threshold=.02,
		top_k=5000,
		nms_threshold=.4,  # NMS = non-maximum suppression. Will remove overlapping detections. NMS threshold = how much two detections must overlap for one to be suppressed.
		keep_top_k=750,
		vis_threshold=.6
	)

	def __init__(self, *args, backbone='mobile', pretrained_path='mobilenet.pth', gpu=True, **kw):
		super().__init__(*args, **kw)

		if backbone.lower() in ('mobile', 'mobilenet'):
			self._net_cfg = cfg_mnet
		elif backbone.lower() in ('resnet', 'resnet50', 'resnet-50'):
			self._net_cfg = cfg_re50
		else:
			raise ValueError(f"Unknown backbone network: {backbone}")
		self._pretrained_path = pretrained_path
		self._gpu = gpu
		self._device = torch.device('cuda' if gpu else 'cpu')

		with working_dir(ROOT/'external/RetinaFace'):
			self.model = models.retinaface.RetinaFace(cfg=self._net_cfg, phase='test')
		self._load_model()
		self.model.eval()
		self.model = self.model.to(self._device)

	def _detect(self, img):
		img = np.float32(img)

		im_height, im_width, _ = img.shape
		scale = torch.Tensor([img.shape[1], img.shape[0], img.shape[1], img.shape[0]])
		img -= (104, 117, 123)
		img = img.transpose(2, 0, 1)
		img = torch.from_numpy(img).unsqueeze(0)
		img = img.to(self._device)
		scale = scale.to(self._device)

		loc, conf, landms = self.model(img)

		priorbox = PriorBox(self._net_cfg, image_size=(im_height, im_width))
		priors = priorbox.forward()
		priors = priors.to(self._device)
		prior_data = priors.data
		boxes = decode(loc.data.squeeze(0), prior_data, self._net_cfg['variance'])
		boxes = boxes * scale
		boxes = boxes.cpu().numpy()
		scores = conf.squeeze(0).data.cpu().numpy()[:, 1]
		landms = decode_landm(landms.data.squeeze(0), prior_data, self._net_cfg['variance'])
		scale1 = torch.Tensor([img.shape[3], img.shape[2], img.shape[3], img.shape[2],
								img.shape[3], img.shape[2], img.shape[3], img.shape[2],
								img.shape[3], img.shape[2]])
		scale1 = scale1.to(self._device)
		landms = landms * scale1
		landms = landms.cpu().numpy()

		# ignore low scores
		inds = np.where(scores > self.cfg.confidence_threshold)[0]
		boxes = boxes[inds]
		landms = landms[inds]
		scores = scores[inds]

		# keep top-K before NMS
		order = scores.argsort()[::-1][:self.cfg.top_k]
		boxes = boxes[order]
		landms = landms[order]
		scores = scores[order]

		# do NMS
		dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32, copy=False)
		keep = py_cpu_nms(dets, self.cfg.nms_threshold)
		# keep = nms(dets, args.nms_threshold,force_cpu=args.cpu)
		dets = dets[keep, :]
		landms = landms[keep]

		# keep top-K after NMS
		dets = dets[:self.cfg.keep_top_k, :]
		landms = landms[:self.cfg.keep_top_k, :]

		# Filter out low confidence detections and irrelevant landmarks (nose, mouth)
		detections = []
		for det, landm in zip(dets, landms):
			face = np.concatenate((det[:2], det[2:4] - det[:2]))
			f_confidence = det[4]
			if f_confidence < self.cfg.vis_threshold:
				continue

			# Black magic: A face is roughly 5 eyes wide and 10 eyes tall.
			# We add some slack to make sure we get the entire eye in.
			eye_width = face[2] / 4
			eye_height = face[3] / 8

			# Also the landmark is a bit higher than the centre of the eye, so we divide the height by 3 instead of 2 when subtracting.
			# Also clamp detections to the face
			eyes = [
				Detection(*(centre - (eye_width/2, eye_height/3)), eye_width, eye_height).clamp(*face)
				for centre in (landm[:2], landm[2:4])
			]

			detections.append(FaceDetection(*face, f_confidence, *eyes))

		return detections

	def _check_keys(self, pretrained_state_dict):
		ckpt_keys = set(pretrained_state_dict.keys())
		model_keys = set(self.model.state_dict().keys())
		used_pretrained_keys = model_keys & ckpt_keys
		unused_pretrained_keys = ckpt_keys - model_keys
		assert len(used_pretrained_keys) > 0, 'load NONE from pretrained checkpoint'

	@staticmethod
	def _remove_prefix(state_dict, prefix):
		f = lambda x: x.split(prefix, 1)[-1] if x.startswith(prefix) else x
		return {f(key): value for key, value in state_dict.items()}

	def _load_model(self):
		if self._gpu:
			device = torch.cuda.current_device()
			pretrained_dict = torch.load(self._pretrained_path, map_location=lambda storage, loc: storage.cuda(device))
		else:
			pretrained_dict = torch.load(self._pretrained_path, map_location=lambda storage, loc: storage)
		if "state_dict" in pretrained_dict.keys():
			pretrained_dict = self._remove_prefix(pretrained_dict['state_dict'], 'module.')
		else:
			pretrained_dict = self._remove_prefix(pretrained_dict, 'module.')
		self._check_keys(pretrained_dict)
		self.model.load_state_dict(pretrained_dict, strict=False)
