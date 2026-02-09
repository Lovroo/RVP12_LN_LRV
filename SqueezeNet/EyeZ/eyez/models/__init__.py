from abc import ABC, abstractmethod
from scipy.spatial.distance import cdist


class RecognitionModel(ABC):
	"""	Base class for all recognition models. """

	@abstractmethod
	def extract_features(self, img, **kw):
		"""
		Process input image(s) and return the corresponding feature vector(s).

		Arguments:
			img: Input image(s).

		Returns:
			Feature vector(s) as numpy array(s).
		"""

	def dist_matrix(self, feature_vectors, metric='cosine', **kw):
		"""
		Compute the distance matrix between the given feature vectors.

		Arguments:
			feature_vectors (Collection): Collection of the feature vectors.
			metric (str): Distance metric to use (see `scipy.spatial.distance.cdist` for available metrics). Defaults to `'cosine'`.

		Returns:
			Distance matrix as numpy array.
		"""
		return cdist(feature_vectors, feature_vectors, metric=metric)

	def __init_subclass__(cls, rgb=True):
		cls.accepts_rgb_input = rgb
