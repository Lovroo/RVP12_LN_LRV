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

from PIL import Image
import re
import shutil
from matej.string import multi_replace


IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')


def separate_eyes(source_dir, target_dir):
	if not os.path.isdir(source_dir):
		raise ValueError(f"{source_dir} is not a directory.")

	cls_dirs = [i for i in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, i))]
	source_dirs = [os.path.join(source_dir, i) for i in cls_dirs]

	Parallel(n_jobs=-1)(
		delayed(_process_image)(fname, source, target_dir)
		for source in source_dirs
		for fname in os.listdir(source)
	)


def _process_image(fname, source, target_dir):
	f = os.path.join(source, fname)
	bname, ext = os.path.splitext(fname)
	if not os.path.isfile(f) or ext.lower() not in IMG_EXTS or not re.match(r'\d+[LR]_[lrsu]_\d+', bname):
		return

	print(f"Processing file {fname}")

	target = os.path.join(target_dir, bname.split('_')[0])
	os.makedirs(target, exist_ok=True)
	target_f = os.path.join(target, fname)
	shutil.copyfile(f, target_f)


if __name__ == '__main__':
	source = sys.argv[1] if len(sys.argv) > 1 else os.path.join(EYEZ, 'SBVPI', 'Resized', '480x360_mirrored')
	target = sys.argv[2] if len(sys.argv) > 2 else os.path.join(source, '..', '480x360_full')
	separate_eyes(source, target)
