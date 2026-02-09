from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Mapping, Sequence
from matej.callable import partial
from matej.collections import dfilter, dzip, ensure_iterable, shuffled, sum_
from matej.string import print_conditional
import numpy as np
import operator as op
from pathlib import Path
import random


class Split(Sequence, ABC):
	"""
	Abstract class representing a `Dataset` split.

	Attributes
	----------
	dataset : `eyez.data.sets.Dataset`
		The dataset that was split.
	type : type[`eyez.data.sets.Dataset`]
		`Dataset` subclass of the dataset used in the split.
	cls.ignore_shuffle : bool
		Whether to ignore the `shuffle` parameter when performing a new split.
	"""

	def __init__(self, dataset, shuffle=True, verbose=True):
		"""
		Construct a `Dataset` split.

		Parameters
		----------
		dataset : `eyez.data.sets.Dataset`
			The dataset to split.
		shuffle : bool, default=True
			Whether to shuffle the dataset before splitting.
		verbose : bool, default=True
			Whether to print split information after initialisation.
		"""

		self.dataset = dataset
		self.type = type(self.dataset)
		self._split = None
		self.new_split(shuffle)
		print_conditional(self, verbose)

	@classmethod
	def __init_subclass__(cls, ignore_shuffle=False):
		"""
		Initialise a subclass of `Split`.

		Parameters
		----------
		ignore_shuffle : bool, default=False
			Whether to ignore the `shuffle` parameter when performing a new split.
		"""
		cls.ignore_shuffle = ignore_shuffle

	def new_split(self, shuffle=True):
		"""
		Perform a new split with the same dataset and parameters.

		Parameters
		----------
		shuffle : bool, default=True
			Whether to shuffle the dataset before splitting.
		"""

		if shuffle and not self.ignore_shuffle:
			self.dataset = shuffled(self.dataset)
		self._split = self._new_split()

	@abstractmethod
	def _new_split(self):
		"""
		Override this in subclasses to perform and return the split.

		Returns
		-------
		split : Collection[Dataset]
			Collection of folds, each its own `Dataset`.
		"""

	def __str__(self):
		return f"Splitting dataset into {len(self)} folds with sizes ({[len(f) for f in self]})."

	def __getitem__(self, index):
		try:
			# Return a single fold
			return self._split[index]
		except TypeError:
			# Return multiple folds as a single Dataset
			return sum_(self._split[i] for i in index)

	def __len__(self):
		return len(self._split)

	def __iter__(self):
		return iter(self._split)


class NamedSplit(Split, Mapping, ABC):
	@classmethod
	def __init_subclass__(cls, *args, keys=None, **kw):
		cls._default_keys = keys
		return super().__init_subclass__(*args, **kw)

	def __init__(self, *args, keys=None, **kw):
		self._keys = self._default_keys if keys is None else keys
		super().__init__(*args, **kw)

	@abstractmethod
	def _new_split(self):
		"""
		Override this in subclasses to perform and return the split.

		Returns
		-------
		split : Union[Sequence[Dataset], Mapping[str, Dataset]]
			If `keys` was passed to `__init__` or `__init_subclass__`, `split` can be a `Sequence` of `Dataset`s in the same order as the `keys`.
			Otherwise it should be the Mapping of fold names to `Dataset`s .
		"""

	def new_split(self, *args, **kw):
		super().new_split(*args, **kw)
		if not isinstance(self._split, Mapping):
			self._split = dzip(self._keys, self._split)

	def keys(self):
		return self._split.keys()

	def values(self):
		return self._split.values()

	def items(self):
		return self._split.items()

	def __getitem__(self, key):
		return self._split[key]

	def __contains__(self, key):
		return key in self._split


class TrainValTestSplit(NamedSplit, keys=('train', 'testiranje', 'test')):
	"""
	Train, validation, and test split.

	Attributes
	----------
	ratio : Collection[float]
		The train, validation, and test dataset sizes. If 0, the corresponding dataset is not included.
	disjoint : str
		Which subset(s) are subject disjoint with train. Can be `'none'`, `'testiranje'`, `'test'`, or `'all'`.
	"""

	def __init__(self, dataset, ratio=(.6, .2, .2), *args, subject_disjoint='none', **kw):
		"""
		Split `dataset` into a train, validation, and test dataset.

		Parameters
		----------
		ratio : Collection[float], default=(.6, .2, .2)
			The relative size of the train, validation, and test dataset. Can be 0 if any of them are not desired.
		subject_disjoint : str, default='none'
			Which subset(s) should be subject disjoint with train. Can be `'none'`, `'testiranje'`, `'test'`, or `'all'`.
			If you passed custom `keys` to `__init__` or `__init_subclass__`, `'testiranje'` and `'test'` should be replaced
			with the corresponding entries from `keys`. Note that with subject-disjoint sets, the distribution ratio won't be exact.
		"""

		self.ratio = (np.array(ratio) / sum(ratio) * len(dataset)).astype(int)
		self.disjoint = subject_disjoint.lower()
		super().__init__(dataset, *args, **kw)

	def _new_split(self):
		if self.disjoint == 'none':
			p1 = self.ratio[0]
			p2 = self.ratio[0] + self.ratio[1]
			split = dzip(self._keys, (self.dataset[:p1], self.dataset[p1:p2], self.dataset[p2:]))
		else:
			split = defaultdict(list)
			# Find all the subject IDs
			try:
				subjects = {s.id for s in self.dataset}
			except AttributeError as e:
				raise AttributeError("Samples must have an id attribute if subject_disjoint is not 'none'.") from e
			# Add subjects to the subject-disjoint sets
			for subset, size in zip(self._keys[1:], self.ratio[1:]):
				if self.disjoint in (subset, 'all'):
					while len(split[subset]) < size:
						self._add_random_subject(split[subset], self.dataset, subjects)
			# Fill the rest of the sets with the remaining subjects
			for s in self.dataset:
				if s.id in subjects:
					if self.disjoint == 'all' or len(split[self._keys[0]]) < self.ratio[0]:
						subset = self._keys[0]
					elif self.disjoint == self._keys[2]:
						subset = self._keys[1]
					else:
						subset = self._keys[2]
					split[subset].append(s)

		# Filter out empty subsets and convert lists of data to Dataset
		return {subset: self.type(data) for subset, data in split.items() if data}

	@staticmethod
	def _add_random_subject(l, data, subjects):
		id = random.choice(tuple(subjects))
		subjects.remove(id)
		l.extend(s for s in data if s.id == id)

	@classmethod
	def from_dir(cls, dir, type=None, *, train=None, val=None, test=None, image_dir=None, mask_dir=None, verbose=True, **kw):
		"""
		Train/validation/test split initialiser that reads samples from a directory.

		Parameters
		----------
		dir : str or Path
			Root directory.
		type : type[Dataset], default=eyez.data.sets.Dataset
			Type of dataset to construct. Should be a subclass of `eyez.data.sets.Dataset` (for example `eyez.data.sets.MOBIUS`).
		train : str, default='train'
			Name of the train subdirectory.
		val : str, default='testiranje'
			Name of the validation subdirectory.
		test : str, default='test'
			Name of the test subdirectory.
		image_dir : str or Path, optional
			Extra path under the train/testiranje/test subdirectories or directly under `dir` to the directory with the images
			(in the case where the split contains separate folders for images and ground truth labels/masks). Can be `''`.
			If `None`, will try to determine the path automatically.
		mask_dir : bool or str or Path, optional
			Extra path under the train/testiranje/test subdirectories or directly under `dir` to the directory with the masks.
			If `True`, `False`, or `None`, will behave like `mask_dir` in `Dataset.from_dir` (only applicable in the case
			where it's located under `dir` directly).
		verbose : bool, default=True
			Whether to print the split information.

		Additional Parameters
		---------------------
		For other keyword arguments see `Dataset.from_dir`.

		Examples
		--------
		If you have this (fairly standard) directory structure for your split:
		/path/to/dataset/
		├── train/
		│   ├── images/
		│   │   ├── 1/
		│   │   │   ├── a.jpg
		│   │   │   ├── b.jpg
		│   │   │   └── ...
		│   │   ├── 2/
		│   │   │   └── ...
		│   │   └── ...
		│   └── masks/
		│       ├── 1/
		│       │   ├── a.png
		│       │   ├── b.png
		│       │   └── ...
		│       ├── 2/
		│       │   └── ...
		│       └── ...
		├── validation/
		│   ├── images/
		│   │   └── ...
		│   └── masks/
		│       └── ...
		└── test/
			├── images/
			│   └── ...
			└── masks/
				└── ...
		you would call this method as:
		>>> split = TrainValTestSplit.from_dir('/path/to/dataset', MyDatasetType, testiranje='validation', image_dir='images', mask_dir='masks')

		while in this case:
		/path/to/dataset/
		├── Images/
		│   ├── train/
		│   │   ├── 1.jpg
		│   │   ├── 2.jpg
		│   │   └── ...
		│   ├── testiranje/
		│   │   └── ...
		│   └── test/
		│       └── ...
		└── Labels/
			├── train/
			│   ├── 1.png
			│   ├── 2.png
			│   └── ...
			├── testiranje/
			│   └── ...
			└── test/
				└── ...
		you would use:
		>>> split = TrainValTestSplit.from_dir('/path/to/dataset', MyDatasetType, image_dir='Images', mask_dir='Labels')
		"""

		split = cls.__new__(cls)
		split._split = {}

		if train is None:
			train = cls._default_keys[0]
		if val is None:
			val = cls._default_keys[1]
		if test is None:
			test = cls._default_keys[2]
		split._keys = (train, val, test)

		dir = Path(dir)
		if type is None:
			from eyez.data.sets import Dataset
			split.type = Dataset
		else:
			split.type = type

		# train/testiranje/test -> Images/Masks case or just train/testiranje/test case
		if any((dir/subset).is_dir() for subset in split._keys):
			for subset in split._keys:
				path = dir/subset
				if image_dir is None:
					path = cls._guess_extra_path(path)
				else:
					path /= image_dir
				split._split[subset] = split.type.from_dir(path, **kw)

		# Images/Masks -> train/testiranje/test case
		else:
			path = cls._guess_extra_path(dir) if image_dir is None else dir/image_dir
			for subset in split._keys:
				image_dir = path/subset
				if mask_dir is not None:
					if isinstance(mask_dir, bool):
						raise TypeError("mask_dir cannot be a boolean in Images/Masks -> train/testiranje/test case")
					mask_dir = dir/mask_dir/subset
				split._split[subset] = split.type.from_dir(image_dir, mask_dir=mask_dir, **kw)

		# Filter out empty subsets
		split._split = dfilter(op.itemgetter(1), split._split.items())

		# Infer parameters of the split
		if train in split._split:
			subjects = {s.id for s in split._split[train]}
			split.disjoint = 'none'
			if val in split._split and not any(s.id in subjects for s in split._split[val]):
				split.disjoint = val
			if test in split._split and not any(s.id in subjects for s in split._split[test]):
				split.disjoint = test if split.disjoint == 'none' else 'all'
		elif val in split._split and test in split._split:
			v, t = split._split[val], split._split[test]
			if len(t) > len(v):
				v, t = t, v
			v = {s.id for s in v}
			split.disjoint = 'all' if not any(s.id in v for s in t) else 'none'
		split.dataset = sum_(split._split.values())
		split.ratio = [len(subset) for subset in split._split.values()]

		print_conditional(split, verbose)
		return split

	@classmethod
	def _guess_extra_path(cls, path):
		for guess in ('Image', 'Original', 'Input'):
			for plural in (guess, guess + 's'):
				for cap in {plural, plural.lower(), plural.upper(), plural.title()}:
					for sp in {cap, cap.replace(' ', ''), cap.replace(' ', '_')}:
						if (path/sp).is_dir():
							return path/sp
		return path

	def __str__(self):
		return f"Splitting into sizes: { {name: len(subset) for name, subset in self.items()} }"


class FoldSplit(Split):
	"""
	Split into folds of the same size (±1 if it cannot be split evenly).
	"""

	def __init__(self, dataset, n_folds=2, *args, **kw):
		"""
		Initialise the split.

		Parameters
		----------
		n_folds : int, default=2
			Number of folds
		For other parameters, see :meth:`Split.__init__`.
		"""

		self.n_folds = n_folds
		super().__init__(dataset, *args, **kw)

	def _new_split(self):
		return [self.type(fold) for fold in np.array_split(self.dataset, self.n_folds)]

	def __str__(self):
		return f"Splitting dataset into {self.n_folds} folds of size ~{len(self[0])}."


class RatioSplit(Split):
	"""
	Split into 2 or more folds at specific points.
	"""

	def __init__(self, dataset, ratio=.5, *args, **kw):
		"""
		Initialise the split.

		Parameters
		----------
		ratio : float or Collection[float], default=.5
			The point(s) at which to split the dataset. Should be on the interval [0, 1].
		For other parameters, see :meth:`Split.__init__`.
		"""

		self.split_points = [round(r * len(dataset)) for r in ensure_iterable(ratio)]
		super().__init__(dataset, *args, **kw)

	def _new_split(self):
		return [self.type(fold) for fold in np.split(self.dataset, self.split_points)]


_default = object()
class AttributeSplit(NamedSplit, ignore_shuffle=True):
	"""
	Split by an attribute of the Samples.

	Note that this split does not guarantee order preservation of the samples and it ignores the `shuffle` parameter.
	"""

	def __init__(self, dataset, by, bins=_default, ordered_bins=False, *args, **kw):
		"""
		:param by: Key to group by. Can be a string (denoting the attribute name) or a function mapping a sample to a corresponding key value.
				   The key values should be hashable.
		:type by:  str or Callable
		:param bins: Value bins to group the samples into. Can be a collection of values [x1,...,xn] or a single value.
					 This will split the dataset into n+1 bins (x=x1, x=x2, ..., x=xn, x∉{x1,...,xn}).
					 By default the bins will be all values of `by` over the dataset.
		:param bool ordered_bins: If `True`, the dataset will instead be split into bins (x<=x1, x1<x<=x2, ..., x>xn).

		For other parameters, see `Split.__init__`
		"""

		self.f = partial(getattr, ..., by) if isinstance(by, str) else by
		self.bins = bins
		self._ordered = ordered_bins
		super().__init__(dataset, *args, **kw)

	def _new_split(self):
		if self.bins is _default:
			self.bins = {self.f(s) for s in self.dataset}

		self.bins = ensure_iterable(self.bins, str)

		if self._ordered:
			self.bins = sorted(self.bins)
			return [self.type([
				s for s in self.dataset
				if (i == 0 or self.f(s) > self.bins[i-1])
				and (i == len(self.bins) or self.f(s) <= self.bins[i])
			]) for i in range(len(self.bins))]
		else:
			# We use _default for the last bin (x∉{x1,...,xn})
			split = {bin: [] for bin in (*self.bins, _default)}
			for s in self.dataset:
				v = self.f(s)
				if v in split:
					split[v].append(s)
				else:
					split[_default].append(s)
			return [self.type(bin) for v, bin in split.items() if bin or v is not _default]


class GPSplit(NamedSplit):
	def __init__(self, *args, **kw):
		self.gallery = None
		self.probe = None
		super().__init__(*args, **kw)

	def new_split(self, *args, **kw):
		super().new_split(*args, **kw)
		self.gallery, self.probe = self._split

	def __str__(self):
		return f"Placing {len(self.gallery)} images in gallery and {len(self.probe)} in probe."


class GPRatioSplit(GPSplit, RatioSplit):
	def _new_split(self):
		return self.type(self.dataset[:self.split_points[0]]), self.type(self.dataset[self.split_points[0]:])


class GPGazeSplit(GPSplit):
	def __init__(self, dataset, directions=4, *args, **kw):
		"""
		:param directions: Directions to include in gallery. If integer (1<=x<=4), x directions will be randomly sampled for each subject.
		                   If collection of directions, one sample for each of the directions will be used.
		:type directions:  int or Iterable[Direction]

		For other parameters, see `Split.__init__`
		"""
		self.dirs = directions
		super().__init__(dataset)

	def _new_split(self):
		g = []
		p = []

		for s in self.dataset:
			# int directions
			try:
				if sum(s.label == g.label for g in g) >= self.dirs:
					p.append(s)
					continue
			# collection of directions
			except TypeError:
				if s.gaze not in self.dirs:
					p.append(s)
					continue
			if any(s.label == g.label and s.direction == g.direction for g in g):
				p.append(s)
			else:
				g.append(s)

		self.gallery = self._dataset(g)
		self.probe = self._dataset(p)
		return self.gallery, self.probe
