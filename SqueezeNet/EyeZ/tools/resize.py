#!/usr/bin/env python3

# Always import these
import os
import sys
from pathlib import Path
from ast import literal_eval
from matej.collections import DotDict, ensure_iterable
from matej.callable import make_module_callable
import argparse
from tkinter import *
from tkinter.colorchooser import askcolor
import tkinter.filedialog as filedialog
from joblib.parallel import Parallel, delayed

# If you need EYEZ
ROOT = Path(__file__).absolute().parent.parent
if str(ROOT) not in sys.path:
	sys.path.append(str(ROOT))
from eyez.utils import EYEZ

import numpy as np
from PIL import Image
import re


PRIMARY_CHANNELS = ('periocular', 'sclera')
SECONDARY_CHANNELS = ('canthus', 'eyelashes', 'iris', 'pupil', 'vessels')
IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')
NAMING = r'\d+[LR]_[lrsu]_\d+'


# Defaults
SIZE = (480, 360)
SRC = os.path.join(EYEZ, 'SBVPI', 'SBVPI_with_masks')


def resize(size=SIZE, source=SRC, target=None, check_for_channels=True, convert_original=False):
	if isinstance(size, str):
		size = literal_eval(size)
	if not os.path.isdir(source):
		raise ValueError(f"{source} is not a directory.")
	if not target:
		target = os.path.join(source, '..', 'Resized', 'x'.join(str(i) for i in size))
	if isinstance(check_for_channels, str):
		check_for_channels = literal_eval(check_for_channels)
	if isinstance(convert_original, str):
		convert_original = literal_eval(convert_original)

	Parallel(n_jobs=-1)(
		delayed(_process_file)(root, file, source, target, size, check_for_channels, convert_original)
		for root, _, files in os.walk(source)
		for file in files
	)


def _process_file(root, fname, source, target, size, check_for_channels, convert_original):
	f = os.path.join(root, fname)
	bname, ext = os.path.splitext(fname)
	if not os.path.isfile(f) or ext.lower() not in IMG_EXTS or not re.fullmatch(NAMING, bname):
		return

	print(f"Processing file: {fname}")
	tgt_root = os.path.join(target, os.path.relpath(root, source))
	os.makedirs(tgt_root, exist_ok=True)

	_resize(size, f, os.path.join(tgt_root, fname), convert=convert_original)
	if not check_for_channels:
		return

	for channel in PRIMARY_CHANNELS + SECONDARY_CHANNELS:
		for ext in IMG_EXTS:
			fname = f'{bname}_{channel}{ext}'
			f = os.path.join(root, fname)
			if not os.path.isfile(f):
				continue

			print(f"Processing file: {fname}")
			_resize(size, f, os.path.join(tgt_root, fname), convert=True)
			break


def _resize(size, src_f, tgt_f, convert=False):
	img = Image.open(src_f)
	resampler = Image.LANCZOS if all(new_size <= old_size for new_size, old_size in zip(size, img.size)) else Image.BICUBIC
	img = img.resize(size, resample=resampler)
	if convert:
		img = img.convert('L').point(lambda x: 255 if x >= 128 else 0, mode='1')
	img.save(tgt_f)


if __name__ == '__main__':
	resize(*sys.argv[1:])
