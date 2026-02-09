from collections.abc import Sequence
from enum import Enum
from matej.collections import lmap_ as lmap
from pathlib import Path
import random
import re
from tqdm import tqdm

from .split import *
from EyeZ.eyez.utils import IMG_EXTS


class Direction(Enum):
	""" `Enum` for gaze direction labels and left/right eye labels. """
	LEFT = L = 'l'
	RIGHT = R = 'r'
	STRAIGHT = S = CENTRE = CENTER = C = 's'
	UP = U = 'u'

	def __str__(self):
		return self.name.title()


class Sample:
	"""
	Dataset sample class.

	When subclassing this for your own dataset class, see the `__init_subclass__` documentation for more info on passing the file name regexes.
	See `eyez.data.sets.sbvpi.SBVPISample` or `eyez.data.sets.mobius.MOBIUSSample` for a subclass example.

	Attributes
	----------
	f : Path
		Path to the image file.
	basename : str
		File name without the extension.
	mask : Path or Dict[str, Path]
		Path to the mask file or a dictionary with keys corresponding to the channels in the `mask_regex` passed to `__init_subclass__` and
		values corresponding to the respective file paths. If `None`, the sample has no corresponding masks.
	id : int or str
		Sample's ID, extracted from the file name using the `id` group in the `regex` passed to `__init_subclass__`.
		If your samples have non-numerical IDs, you can override the `_postprocess_attributes` method to avoid the conversion to int.
	label : int
		Sample's class label.
	Other attributes are extracted from the file name using the `regex` passed to `__init_subclass__`.
	"""

	_match = re.compile(r'(?P<id>\d+)').fullmatch
	_mask_match = re.compile(r'(?P<basename>.+)').fullmatch
	_regex_on_full_path = False
	_extensions = IMG_EXTS
	_mask_extensions = _extensions

	@classmethod
	def __init_subclass__(cls, regex=None, mask_regex=None, regex_on_full_path=None, valid_extensions=None, valid_mask_extensions=None, *args, **kw):
		r"""
		Initialiser for subclasses of `Sample`.

		Parameters
		----------
		regex : str or re.Pattern, default=r'(?P<id>\d+)'
			Regex for parsing the sample's file name. Used for validation and extracting attributes from the file name.
			For example, if the regex `r'(?P<id>\d+)_(?P<gender>[fm])'` is passed, and the `Sample` is constructed from a file with
			the name '52_f.jpg', the sample will be considered valid with `sample.id = 52` and `sample.gender = 'f'`.
			When subclassing `Sample`, this regex must contain the numerical `id` group, which will be converted to int and used
			as the sample's class label (you can change the label in your subclass's `__init__` method by assigning to `self.label`).
			If your samples have non-numerical IDs, you can override the `_postprocess_attributes` method to avoid the conversion to int.
			Defaults to `r'(?P<id>\d+)'`, which expects the file name to be a single number, which will be used as the sample's label.
		mask_regex : str or re.Pattern, default=r'(?P<basename>.*)'
			Regex for parsing the sample's mask file name(s). Used when finding corresponding mask(s) for the sample.
			The regex must contain a `basename` group, which matches the sample's file name without the extension. It may also contain
			a `channel` group, which will be used as the key in the `Sample`'s `mask` dictionary (in case of multi-file masks, where
			each file is a binary singleclass mask for a single channel).
			For example, if the regex `r'(?P<basename>.*)_(?<channel>[a-z]+)'` is passed, the mask file '52_f_sclera.png' will belong
			to the `Sample` with `sample.bname = '52_f'` and `sample.mask['sclera'] = Path('/path/to/52_f_sclera.png)'`.
			Defaults to `r'(?P<basename>.*)'`, expecting the mask basename to be the same as the sample basename.
		regex_on_full_path : bool, default=False
			Whether to match the `regex` on the full file path or just the file name.
			When `True`, make sure to match \ and / equivalently in the regexes for portability between Unix and Windows
		valid_extensions : Collection[str], default=IMG_EXTS
			List of valid file extensions. Defaults to `eyez.utils.IMG_EXTS`.
		valid_mask_extensions : Collection[str], default=`valid_extensions`
			List of valid mask file extensions. By default, has the same value as `valid_extensions`.

		Examples
		--------
		>>>	class GenderedSample(Sample, regex=r'(?P<id>.+)_(?P<gender>[fm])', mask_regex=r'(?P<basename>.*)_(?<channel>[a-z]+)'):
			...
		"""

		super().__init_subclass__(*args, **kw)
		if regex is not None:
			cls._match = re.compile(regex).fullmatch
		if mask_regex is not None:
			cls._mask_match = re.compile(mask_regex).fullmatch
		if regex_on_full_path is not None:
			cls._regex_on_full_path = regex_on_full_path
		if valid_extensions is not None:
			cls._extensions = valid_extensions
			cls._mask_extensions = valid_extensions
		if valid_mask_extensions is not None:
			cls._mask_extensions = valid_mask_extensions

	def __init__(self, f, mask=None):
		"""
		Construct a Sample from a file path.

		Parameters
		----------
		f : str or Path
			Path to the image file.
		mask : str or Path or Dict[str, Union[str, Path]], default=None
			Path to the mask file or a dictionary with keys corresponding to the channels and values corresponding to
			the respective mask file paths. If `None`, the sample has no corresponding masks.
		"""

		self.f = Path(f)
		self.basename = self.f.stem
		self.mask = mask
		if isinstance(self.mask, dict):
			for k, v in self.mask.items():
				self.mask[k] = Path(v)
		elif self.mask is not None:
			self.mask = Path(self.mask)

		self.__dict__.update(self._match(str(f) if self._regex_on_full_path else self.basename).groupdict())
		self._postprocess_attributes()

		self.label = self.id

	def _postprocess_attributes(self):
		"""
		Postprocess the attributes extracted from the file name.

		Override this method in your subclass if you want the attributes to be anything other than strings
		or if you don't want the ID to be converted to an `int`.
		"""
		self.id = int(self.id)

	def __eq__(self, other):
		if isinstance(other, Sample):
			return self.label == other.label and self.f == other.f
		return NotImplemented

	def __hash__(self):
		return hash((self.label, self.f))

	def __str__(self):
		return f"{type(self).__name__} {self.basename} ({self.f})"

	def __lt__(self, other):
		""" Make Samples sortable by id first, basename second. """
		if isinstance(other, Sample):
			# We also make them sortable by file path, to prevent a sample from being both equal and less than another (not really important in reasonable use cases)
			return (self.id, self.basename, self.f) < (other.id, other.basename, self.f)
		return NotImplemented

	@classmethod
	def valid(cls, f, mask=False):
		""" Check if a file matches the `Sample` image or mask file regex. """
		match = cls._mask_match if mask else cls._match
		valid_extensions = cls._mask_extensions if mask else cls._extensions
		bname, ext = Path(f).stem, Path(f).suffix
		return match(str(f) if cls._regex_on_full_path else bname) and any(ext.lower() in {x.lower(), '.' + x.lower()} for x in valid_extensions)


class Dataset(Sequence):
	"""
	Dataset class, which contains `Sample`s.

	This class provides methods for reading the samples from a folder, iterating over them, and manipulating them in various ways.
	"""

	_sample_cls = Sample

	@classmethod
	def __init_subclass__(cls, sample_cls=None):
		"""
		Initialiser for subclasses of `Dataset`.

		Parameters
		----------
		sample_cls : Type[Sample], default=Sample
			The `Sample` subclass to use for this dataset.

		Examples
		--------
		>>>	class GenderedDataset(Dataset, sample_cls=GenderedSample):
			pass
		"""

		if sample_cls is not None:
			cls._sample_cls = sample_cls

	def __init__(self, data=None):
		"""
		Construct a `Dataset` from a collection of `Samples`.

		Parameters
		----------
		data : Iterable[Sample], default=None
			Collection of Samples to build the dataset from. If `None`, will create an empty dataset.
		"""

		self.data = list(data) if data is not None else []
		for s in self:
			if not isinstance(s, self._sample_cls):
				raise TypeError(f"Bad data type: {type(s)}")

	@property
	def classes(self):
		""" Iterator over the dataset's class labels. """
		for s in self:
			yield s.label

	@classmethod
	def from_dir(cls, dir, mask_dir=False, *args, both_eyes_same_class=False, mirrored_id=None, **kw):
		"""
		Initialise a `Dataset` from a directory. Also assign the class lables (see `assign_class_labels`).

		Parameters
		----------
		dir : str or Path
			Root directory for images.
		mask_dir : bool or str or Path, default=False
			Root directory for masks.
			If it's a relative path (this includes `''`, which is equivalent to `'.'`), will resolve it from `dir`.
			If `True`, will try to guess (`dir`/../Masks, `dir`/Masks, `dir`/../Annotations, etc.).
			If `False` (or `None`), masks won't be read.
		*args, **kw
			Additional arguments to pass to the `Dataset` constructor.

		Additional Parameters
		---------------------
		For `both_eyes_same_class` and `mirrored_id`, see the `assign_class_labels` method.
		"""

		dir = Path(dir)

		if mask_dir is True:
			mask_dir = cls._guess_mask_dir(dir)
		elif mask_dir is not False and mask_dir is not None:
			mask_dir = Path(mask_dir)
			if not mask_dir.is_absolute():
				mask_dir = dir/mask_dir

		if mask_dir:
			data = cls._read_masked_samples(dir, mask_dir)
		else:
			data = cls._read_samples(dir)

		dataset = cls(data, *args, **kw)
		dataset.assign_class_labels(both_eyes_same_class, mirrored_id)
		dataset.sort()
		print(f"Found {len(dataset.data)} images belonging to {len(set(dataset.classes))} classes.")

		return dataset

	@staticmethod
	def _guess_mask_dir(dir):
		for guess in ('Mask', 'Annotation', 'GT', 'Ground truth', 'Label'):
			for plural in (guess, guess + 's'):
				for cap in {plural, plural.lower(), plural.upper(), plural.title()}:
					for sp in {cap, cap.replace(' ', ''), cap.replace(' ', '_')}:
						for mask_dir in dir.parent/sp, dir/sp:
							if mask_dir.is_dir():
								return mask_dir
		raise ValueError(f"No mask dir found in {dir.parent}")

	@classmethod
	def _read_masked_samples(cls, dir, mask_dir):
		if not dir.is_dir():
			raise ValueError(f"{dir} is not a directory.")
		if not mask_dir.is_dir():
			raise ValueError(f"{mask_dir} is not a directory.")

		# We need the sample class to match filenames and instantiate the Samples
		s_cls = cls._sample_cls

		# Find valid image and mask files
		img_fs = cls._find_valid_files(dir, "Finding samples")
		mask_fs = cls._find_valid_files(mask_dir, "Finding masks", True)
		if not mask_fs:
			print(f"No masks found in {mask_dir}. Returning images only.")
			return [s_cls(f) for f in img_fs]

		# Find which mask(s) belong to which file
		mask_matches = defaultdict(dict)
		for f in mask_fs:
			match = s_cls._mask_match(f if s_cls._regex_on_full_path else f.stem)  #pylint: disable=protected-access
			if 'channel' in match.groupdict():
				mask_matches[match['basename']][match['channel']] = f
			else:
				mask_matches[match['basename']] = f

		# Samples without matches should have None as their mask for consistency
		mask_matches = {f.stem: mask_matches.get(f.stem) for f in img_fs}

		# Construct and return the samples
		return [s_cls(f, mask_matches[f.stem]) for f in img_fs]

	@classmethod
	def _read_samples(cls, dir):
		if not dir.is_dir():
			raise ValueError(f"{dir} is not a directory.")
		return lmap(cls._sample_cls, cls._find_valid_files(dir, "Finding samples"))

	@classmethod
	def _find_valid_files(cls, dir, tqdm_text, mask=False):
		return [
			f
			for f in tqdm(dir.rglob('*'), desc=tqdm_text)
			if cls._sample_cls.valid(f, mask)
		]

	def assign_class_labels(self, both_eyes_same_class=False, mirrored_id=None):
		"""
		Assign class labels to the samples in the dataset.

		The class labels will be consecutive integers starting from 0 and sorted by the sample IDs.
		For instance, if you samples have IDs 3, 1, 5, 8, 5, their class labels will be 1, 0, 2, 3, 2.

		Parameters
		----------
		both_eyes_same_class : bool, default=False
			Whether both eyes should be counted as the same class. If `False`, the left eye will be given the first available label
			and the right eye the next. Note that in this case, the `Sample`s must have an `eye` attribute.
		mirrored_id : int or str or `re.Pattern`, default=None
			How to determine the mirrored class. If `None`, all eyes will be counted as distinct classes.
			If int, will assume all `Sample` IDs are ints, and will consider ID the same class as ID + `mirrored_id`.
			Otherwise, `mirrored_id` should be a regex expression that will be matched against the `Sample` IDs.
			In this case, it should contain a named group `id` that will match the original's ID. For instance,
			if `mirrored_id` is passed in as `r'(?P<id>.*)_m'`, then the ID `1a8f_m` will be considered the same class as `1a8f`.
			Note that if `both_eyes_same_class` is `False`, the mirrored samples will have their eye labels flipped (since eyes
			swap positions when mirrored), so with `mirrored_id = 100` and `both_eyes_same_class = False`, the sample with
			`s.id = 1` and `s.eye = 'L'` will be considered the same class as the sample with `s.id = 101` and `s.eye = 'R'`.
		"""

		if any(isinstance(s.id, str) for s in self.data) and any (isinstance(s.id, int) for s in self.data):
			raise TypeError("Mixed types for sample IDs.")

		ids = [s.id for s in self.data]

		if not both_eyes_same_class:
			# Ensure the eyes are marked as 0 and 1 (in case the eye attribute is a string or an enum value)
			try:
				# Enum case
				eyes = [s.eye.value for s in self.data]
			except TypeError:
				# int or str case
				eyes = [s.eye for s in self.data]
			lr_eyes = sorted(set(eyes))
			eyes = map(lr_eyes.index, eyes)

		# Mirrorise the IDs if necessary
		if mirrored_id:
			if isinstance(mirrored_id, int):
				ids, is_mirrored = self._mirrorise_ints(ids, mirrored_id)
			else:
				ids, is_mirrored = self._mirrorise_strs(ids, mirrored_id)

			if not both_eyes_same_class:
				# If mirrored, the eye labels are flipped and need to be adjusted
				eyes = [1 - e if m else e for e, m in zip(eyes, is_mirrored)]

		if not both_eyes_same_class:
			ids = [2 * id + eye if isinstance(id, int) else id + str(eye) for id, eye in zip(ids, eyes)]

		# Sort the adjusted IDs to get the final labels
		sorted_ids = sorted(set(ids))
		labels = map(sorted_ids.index, ids)

		for sample, label in zip(self.data, labels):
			sample.label = label

	@staticmethod
	def _mirrorise_ints(ids, mirrored_id):
		if any(isinstance(id, str) for id in ids):
			raise TypeError("Cannot use int mirrored_offset with str IDs.")

		# Determine if IDs start with 0 or 1
		# This will fail if IDs start with 0, but 0 isn't included in the data and mirrored 0 (i.e. ID exactly mirrored_id) is included in the data
		mirrored_start = mirrored_id + min(min(ids), 1)

		# Determine which IDs are mirrored
		is_mirrored = [id >= mirrored_start for id in ids]

		# Return the mirrored IDs and whether they are mirrored
		ids = [id - mirrored_id if m else id for id, m in zip(ids, is_mirrored)]
		return ids, is_mirrored

	@staticmethod
	def _mirrorise_strs(ids, mirrored_id):
		mirrored_id = re.compile(mirrored_id)

		# Determine which IDs are mirrored
		matches = [mirrored_id.fullmatch(str(id)) for id in ids]

		# Return the mirrored IDs and whether they are mirrored
		ids = [m.group('id') if m else id for (id, m) in zip(ids, matches)]
		return ids, matches

	def split(self, split='tvt', /, *args, **kw):
		"""
		Split this dataset into a train, validation, and test set.

		Args:
			split: The type of split to perform. Defaults to `'tvt'`, meaning train, validation, and test set split. Other accepted values are:

				- `'fold'`: K-fold cross-validation split.
				- `'ratio'`: Split by ratio.
				- `'attribute'`: Split by attribute values.
				- `'gp'`: Split into gallery and probe.
				- `'gpratio'`: Split into gallery and probe by ratio.
				For more details as well as various additional split types, see the documentation of the respective classes in `eyez.data.sets.split`.
			*args, **kw: Arguments to pass to the split class constructor.

		Returns:
			The split dataset as a `eyez.data.sets.split.Split`.
		"""

		return {
			'tvt': TrainValTestSplit, 'trainvaltest': TrainValTestSplit,
			'fold': FoldSplit,
			'ratio': RatioSplit,
			'attr': AttributeSplit, 'attribute': AttributeSplit,
			'gp': GPSplit,
			'gpratio': GPRatioSplit,
		}[split.lower()](self, *args, **kw)

	def shuffle(self):
		""" Shuffle the samples in this dataset. """
		random.shuffle(self.data)
		return self

	def sort(self):
		""" Sort the samples in this dataset. """
		self.data.sort()
		return self

	def __getitem__(self, item):
		return self.data[item]

	def __iter__(self):
		return iter(self.data)

	def __len__(self):
		return len(self.data)

	def __add__(self, other):
		# This should make addition resolve to the lowest common superclass in subclasses.
		# This way you can for instance add two different Dataset subclasses and get a Dataset as a result.
		# Such addition may have unintended consequences, particularly if the subclasses add new class attributes.
		if isinstance(other, Dataset):
			mro_self, mro_other = type(self).mro(), type(other).mro()
			for c in mro_self:
				if c in mro_other:
					return c(list(set(self.data + other.data)))  # c should be at least Dataset here, so pylint: disable=abstract-class-instantiated
		return NotImplemented

	def __eq__(self, other):
		if isinstance(other, Dataset):
			return set(self.data) == set(other.data)
		return NotImplemented

	def __str__(self):
		return f"{type(self).__name__}{lmap(str, self.data)}"


#from .mobius import MOBIUS
from .sbvpi import SBVPI
from .sld import SLD
from .smd import SMD
