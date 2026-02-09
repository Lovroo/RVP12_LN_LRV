from collections.abc import Mapping
from enum import Enum
from inspect import signature, Parameter
from matej.collections import is_iterable, ensure_iterable, lmap
import operator as op
from PIL import Image
import torch
from torchvision import transforms as tf
import warnings


class _ImageLoader:
	def __init__(self, dataset, image_size=None, colour_mode='RGB', squeeze=False, **kw):
		self.dataset = dataset
		self.image_size = image_size
		if image_size is not None and not is_iterable(image_size):
			self.image_size = (image_size, image_size)
		self.colour_mode = colour_mode
		self.squeeze = squeeze
		self.transform = self._build_transform(**kw)

	def _get_image_and_target(self, sample):
		img = Image.open(sample.f).convert(self.colour_mode)
		img = self.transform(img)
		if self.squeeze and img.shape[0] == 1:
			img = img.squeeze(0)
		return img, sample.label

	#TODO: Add transform_tensor to docs: https://pytorch.org/vision/stable/transforms.html#transforms-on-torch-tensor-only
	def _build_transform(self, hflip=False, vflip=False, rotate=0, scale=1, translate=0, shear=0, brightness_jitter=0, hue_jitter=0, contrast_jitter=0, saturation_jitter=0, transform=None, transform_tensor=None):
		transforms = []
		if self.image_size is not None:
			transforms.append(tf.Resize(self.image_size))
		if hflip:
			transforms.append(tf.RandomHorizontalFlip(.5 if hflip is True else hflip))
		if vflip:
			transforms.append(tf.RandomVerticalFlip(.5 if vflip is True else vflip))
		if any((rotate, scale - 1, translate, shear)):
			if scale != 1 and not is_iterable(scale):
				scale = (min(1 / scale, scale), max(1 / scale, scale))
			if translate and not is_iterable(translate):
				translate = (translate, translate)
			transforms.append(tf.RandomAffine(rotate, translate, scale, shear))
		if any((brightness_jitter, hue_jitter, contrast_jitter, saturation_jitter)):
			transforms.append(tf.ColorJitter(brightness_jitter, contrast_jitter, saturation_jitter, hue_jitter))
		if transform is not None:
			transforms.append(transform)
		transforms.append(tf.ToTensor())
		if transform_tensor is not None:
			transforms.append(transform_tensor)
		return tf.Compose(transforms)


class _Dataset(torch.utils.data.Dataset, _ImageLoader):
	def __len__(self):
		return len(self.dataset)

	def __getitem__(self, item):
		return self._get_image_and_target(self.dataset[item])


class _IterableDataset(torch.utils.data.IterableDataset, _ImageLoader):
	def __iter__(self):
		yield from map(self._get_image_and_target, self.dataset)


class _MultiLabelImageLoader(_ImageLoader):
	def __init__(self, *args, label_attributes=None, **kw):
		super().__init__(*args, **kw)
		if label_attributes is None:
			label_attributes = 'label'
		self.labels = ensure_iterable(label_attributes, True)

	def _get_image_and_target(self, sample):
		img, _ = super()._get_image_and_target(sample)
		return img, tuple(self._get_label(sample, label) for label in self.labels)

	@staticmethod
	def _get_label(sample, attr):
		value = getattr(sample, attr)
		if not isinstance(value, (int, Enum)):
			raise ValueError(f"Label attribute '{attr}' must be an int or Enum, not {type(value)}")
		if isinstance(value, int):
			return value
		# If it's an Enum (even an int one) return the index of the value,
		# as we need the labels to start from 0 and be contiguous.
		# The ordering should still be the same as it is in the Enum.
		return list(type(value)).index(value)


class _MultiLabelDataset(_MultiLabelImageLoader, _Dataset):
	pass


class _IterableMultiLabelDataset(_MultiLabelImageLoader, _IterableDataset):
	pass


class _MaskedImageLoader(_ImageLoader):
	def __init__(self, *args, load_binary_mask_as_two_class=False, multiclass_colour_order=None, mask_only_transform=None, **kw):
		if 'transform_tensor' in kw:
			raise ValueError("All transforms in a masked dataset will be performed on tensors so pass them to the transform argument")
		super().__init__(*args, **kw)
		self.mask_only_transform = mask_only_transform
		self.binary_two_class = load_binary_mask_as_two_class
		self.common_transform, self.img_only_transform = self.transform
		self.multiclass_order = self._tensorfy(multiclass_colour_order)

	def _get_image_and_target(self, sample):
		#TODO: Make sure you support single-file multiclass masks, multi-file binary masks, and single-file binary masks
		# In this class then: 1) if sample mask is a dict, load and combine it, 2) if sample mask is a single file but only contains black and white (and black and white are not in the mapping), load it as a binary mask, 3) otherwise load it as a multiclass mask
		img = tf.ToTensor()(Image.open(sample.f).convert(self.colour_mode))
		if isinstance(sample.mask, Mapping):
			# Assume binary masks
			img_mask_pair = torch.cat([img] + [tf.ToTensor()(Image.open(mask).convert('1') for mask in sample.mask.values())])
		else:
			mask = Image.open(sample.mask).convert('RGB')
			colours = mask.getcolors()
			if colours is not None:
				colours = lmap(op.itemgetter(1), colours)
			if colours is not None and len(colours) <= 2 and all(c[0] == c[1] == c[2] for c in colours):
				# Binary mask (detected as grayscale + only two colours)
				mask = tf.ToTensor()(mask.convert('1'))
				if self.binary_two_class:
					mask = torch.cat([~mask, mask])
				img_mask_pair = torch.cat([img, mask])
			else:
				# Multiclass mask
				if self.multiclass_order is None:
					warnings.warn(f"{sample.mask} is a multiclass mask but multiclass colour order was not provided. Using sorted colours in the mask as the order. You must ensure all masks contain exactly the same colours.")
					if colours is None:
						raise ValueError("Too many (>256) colours detected in the mask. Please provide a multiclass colour order.")
					self.multiclass_order = self._tensorfy(sorted(colours))
				masks = []
				mask = tf.ToTensor()(mask).permute(1, 2, 0)  # Channels need to be last for colour comparison with torch.isclose
				for colour in self.multiclass_order:
					masks.append(torch.isclose(mask, colour).all(axis=-1))
				img_mask_pair = torch.cat([img] + masks)
		img_mask_pair = self.common_transform(img_mask_pair)
		img_len = len(self.colour_mode)
		img, mask = img_mask_pair[:img_len], img_mask_pair[img_len:]
		img = self.img_only_transform(img)
		if self.mask_only_transform is not None:
			mask = self.mask_only_transform(mask)
		if self.squeeze and img.shape[0] == 1:
			img = img.squeeze(0)
		if mask.shape[0] == 1:
			mask = mask.squeeze(0)
		return img, mask

	@staticmethod
	def _tensorfy(colours):
		if colours is None:
			return None
		colours = [c if isinstance(c, torch.Tensor) else torch.tensor(c, dtype=torch.float32) for c in colours]
		if any((c > 1).any() for c in colours):
			warnings.warn("Multiclass colours were passed with values in range [0, 255]. Normalising to [0, 1]. If you intentionally passed them in range [0, 255] or didn't pass them in at all, this warning is safe to ignore.")
			colours = [c / 255 for c in colours]
		return colours

	def _build_transform(self, *args, mask_transform_types=None, **kw):
		transform = super()._build_transform(*args, **kw)
		if mask_transform_types is None:
			mask_transform_types = (
				tf.Resize, tf.CenterCrop, tf.FiveCrop, tf.RandomCrop, tf.RandomResizedCrop, tf.TenCrop,
				tf.Pad, tf.RandomAffine, tf.RandomPerspective, tf.RandomRotation, tf.RandomHorizontalFlip, tf.RandomVerticalFlip
			)
		return self._filter_transforms(transform, mask_transform_types)

	@classmethod
	def _filter_transforms(cls, transform, mask_classes):
		common_tfs = []
		img_tfs = []
		# Assume transform is a tf.Compose
		for t in transform.transforms:
			if isinstance(t, tf.Compose):
				common, img_only = cls._filter_transforms(t, mask_classes)
				common_tfs.append(common)
				img_tfs.append(img_only)
			elif isinstance(t, tf.ToTensor):
				# We apply ToTensor manually in _get_image_and_target since that currently seems to be the only way to apply same transforms to the image and the mask
				# So just skip any ToTensor transforms
				continue
			elif isinstance(t, mask_classes):
				common_tfs.append(t)
			else:
				img_tfs.append(t)
		return tf.Compose(common_tfs), tf.Compose(img_tfs)


class _MaskedDataset(_MaskedImageLoader, _Dataset):
	pass


class _IterableMaskedDataset(_MaskedImageLoader, _IterableDataset):
	pass


class DataLoader(torch.utils.data.DataLoader):
	""" A torch DataLoader for loading labelled images or image/mask pairs from a dataset. """

	def __init__(self, dataset, *args, iterable=False, label_attributes=None, masks=False, **kw):  #TODO: Also document the dataset keyword arguments (including MaskedImageLoader initialiser and _build_transform arguments)
		"""
		Initialise the DataLoader.

		Parameters
		----------
		dataset : `eyez.data.sets.Dataset`
			The dataset of samples to load.
		iterable : bool, default=False
			Whether to process the dataset using a subclass of `torch.utils.data.IterableDataset` rather than `torch.utils.data.Dataset`.
			Useful for large datasets or datasets that come from a stream.
		multi_label : iterable of str, optional
			The sample attributes to return as the target labels. If `None` (default), only the `label` attribute is returned.
			Only relevant with labelled datasets (`masks=False`).
		masks : bool or iterable of str, default=False
			If `False` (default), the DataLoader will load image/class label pairs. If `True`, the DataLoader will load image/mask pairs.
		*args, **kw
			Additional positional and keyword arguments are passed to the `torch.utils.data.DataLoader` constructor.
		"""

		if label_attributes is not None and masks:
			raise ValueError("label_attributes and masks are mutually exclusive")
		dataset_type = ('_Iterable' if iterable else '_') + ('Masked' if masks else 'MultiLabel' if label_attributes else '') + 'Dataset'
		dataset_type = globals()[dataset_type]
		loader_params = signature(super().__init__).parameters
		loader_kw = {arg: value for arg, value in kw.items() if arg in loader_params and loader_params[arg].kind not in (Parameter.POSITIONAL_ONLY, Parameter.VAR_POSITIONAL)}
		for arg in loader_kw:
			# Pop the loader arguments from the kw dict so they don't get passed to the dataset constructor
			# We can't do this in the comprehension because modifying the dict while iterating over it raises an error
			del kw[arg]
		if label_attributes is not None:
			kw['label_attributes'] = label_attributes
		dataset = dataset_type(dataset, **kw)
		super().__init__(dataset, *args, **loader_kw)
