from . import Dataset, Sample


class SMDSample(Sample, regex=r'.*[\\/](?P<id>\d+)[\\/][^\\/]*', regex_on_full_path=True):
	pass


class SMD(Dataset, sample_cls=SMDSample):
	# SMD only has sclera masks, so mask_channel has to be set
	@classmethod
	def _read_masked_samples(cls, dir, mask_dir, mask_channel):
		if mask_channel is None:
			mask_channel = 'sclera'
		return super()._read_masked_samples(dir, mask_dir, mask_channel)
