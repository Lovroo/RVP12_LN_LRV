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

# Import whatever else is necessary
from PIL import Image
import re
import shutil
from matej.string import multi_replace


IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')


def flip(source_dir, target_dir):
	if not os.path.isdir(source_dir):
		raise ValueError(f"{source_dir} is not a directory.")

	cls_dirs = [i for i in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, i))]
	max_cls = max(int(i) for i in cls_dirs)
	source_dirs = [os.path.join(source_dir, i) for i in cls_dirs]
	target_dirs_original = [os.path.join(target_dir, i) for i in cls_dirs]
	target_dirs_flipped = [os.path.join(target_dir, str(int(i) + max_cls)) for i in cls_dirs]
	for dir in target_dirs_original + target_dirs_flipped:
		os.makedirs(dir, exist_ok=True)

	Parallel(n_jobs=-1)(
		delayed(_process_image)(fname, source, target, flipped_target, max_cls)
		for (source, target, flipped_target) in zip(source_dirs, target_dirs_original, target_dirs_flipped)
		for fname in os.listdir(source)
	)


def _process_image(fname, source, target, flipped_target, max_cls):
	f = os.path.join(source, fname)
	bname, ext = os.path.splitext(fname)
	if not os.path.isfile(f) or ext.lower() not in IMG_EXTS or not re.match(r'\d+[LR]_[lrsu]_\d+', bname):
		return

	print(f"Processing file {fname}")

	target_f = os.path.join(target, fname)
	shutil.copyfile(f, target_f)

	img = Image.open(f).transpose(Image.FLIP_LEFT_RIGHT)
	new_bname = bname.split('_')
	new_bname[0] = str(int(new_bname[0][:-1]) + max_cls) + multi_replace(new_bname[0][-1], {'R': 'L', 'L': 'R'})
	new_bname[1] = multi_replace(new_bname[1], {'l': 'r', 'r': 'l'})
	new_bname = '_'.join(new_bname)
	img.save(os.path.join(flipped_target, f'{new_bname}{ext}'))


class GUI(Tk):
	def __init__(self, init_source, init_target, *args, **kw):
		super().__init__(*args, **kw)
		self.source = None
		self.target = None

		self.frame = Frame(self, height=400, width=500)
		self.frame.pack(fill=BOTH, expand=YES)

		self.source_txt = Entry(self.frame, width=60)
		self.source_txt.insert(END, init_source)
		self.source_txt.grid(column=0, row=0)
		self.source_button = Button(self.frame, text="Browse", command=self.browse_source)
		self.source_button.grid(column=1, row=0)

		self.target_txt = Entry(self.frame, width=60)
		self.target_txt.insert(END, init_target)
		self.target_txt.grid(column=0, row=1)
		self.target_button = Button(self.frame, text="Browse", command=self.browse_target)
		self.target_button.grid(column=1, row=1)

		self.ok_button = Button(self.frame, text="OK", command=self.ok)
		self.ok_button.grid(column=1, row=2)
		self.ok_button.focus()

	def browse_source(self):
		self._browse(self.source_txt)

	def browse_target(self):
		self._browse(self.target_txt)

	def _browse(self, target_txt):
		dir = filedialog.askdirectory(parent=self, initial_dir=EYEZ)
		target_txt.delete(0, END)
		target_txt.insert(END, dir)

	def ok(self):
		self.source = self.source_txt.get()
		self.target = self.target_txt.get()
		self.destroy()


if __name__ == '__main__':
	# Default values
	source = os.path.join(EYEZ, 'SBVPI', 'Resized', '480x360')
	target = os.path.join(EYEZ, 'SBVPI', 'Resized', '480x360_mirrored')

	# If CLI arguments, read them
	if len(sys.argv) > 1:
		source = sys.argv[1]
		target = sys.argv[2] if len(sys.argv) > 2 else os.path.join(source, '..', 'SBVPI_mirrored')
	# Otherwise get the options from a GUI
	else:
		gui = GUI(source, target)
		gui.mainloop()
		if not gui.source:
			sys.exit(0)
		source, target = gui.source, gui.target

	flip(source, target)
