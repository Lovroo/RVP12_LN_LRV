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
import shutil
from matej.string import multi_replace


# Constants
IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff', '.xcf')
CHANNELS = ('sclera', 'periocular', 'iris', 'pupil', 'canthus', 'eyelashes')
VALID_RE = {
	'SBVPI': re.compile(r'(?P<id>\d+)(?P<eye>[LR])_(?P<gaze>[lrsu])_(?P<n>\d+)'),
	'mSBVPI': re.compile(r'(?P<id>\d+)_(?P<phone>\d+)(?P<light>[nip])_(?P<eye>[LR])(?P<gaze>[lrsu])_(?P<n>(\d+)|(bad))')
}


# Default values
SRC_DIR = os.path.join(EYEZ, 'SBVPI', 'SBVPI_flat')
TGT_DIR = os.path.join(EYEZ, 'SBVPI', 'SBVPI_grouped')


def group_by_id(source_dir, target_dir, reverse=False, eyes_diff_id=False):
	if not os.path.isdir(source_dir):
		raise ValueError(f"{source_dir} is not a directory.")

	if reverse:
		cls_dirs = {cls_dir: os.listdir(os.path.join(source_dir, cls_dir)) for cls_dir in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, cls_dir))}
		source_fs = [os.path.join(source_dir, cls_dir, fname) for cls_dir, fnames in cls_dirs.items() for fname in fnames]
		target_fs = [os.path.join(target_dir, fname) for fnames in cls_dirs.values() for fname in fnames]
	else:
		fnames = os.listdir(source_dir)
		matches = list(map(_match, fnames))
		source_fs = [os.path.join(source_dir, fname) for fname, m in zip(fnames, matches) if m]
		target_fs = [os.path.join(target_dir, m.group('id') + ('_' + m.group('eye') if eyes_diff_id else ''), fname) for fname, m in zip(fnames, matches) if m]

	for target_f in target_fs:
		os.makedirs(os.path.dirname(target_f), exist_ok=True)

	Parallel(n_jobs=-1)(
		delayed(_process_image)(source, target)
		for (source, target) in zip(source_fs, target_fs)
	)


def flatten(*args, **kw):
	reverse = not kw.pop('reverse', False)
	return group_by_id(*args, reverse=reverse, **kw)


def _match(f, strict=False):
	bname, ext = os.path.splitext(os.path.basename(f))
	if not ext.lower() in IMG_EXTS:
		return None
	for regex in VALID_RE.values():
		match = regex.fullmatch(bname) if strict else regex.match(bname)
		if match:
			return match
	return None


def _process_image(source_f, target_f):
	fname = os.path.basename(source_f)
	if not _match(fname):
		return
	print(f"Processing {fname}")
	shutil.copyfile(source_f, target_f)


def process_command_line_options():
	ap = argparse.ArgumentParser(description="Group images by their IDs.")
	ap.add_argument('source', type=str, nargs='?', default=SRC_DIR, help="directory to read images from")
	ap.add_argument('target', type=str, nargs='?', default=TGT_DIR, help="directory to copy images to")
	ap.add_argument('-e', '--eyes-diff-id', action='store_true', help="subjects' left and right eyes are different IDs")
	ap.add_argument('-r', '--reverse', action='store_true', help="flatten directory instead")
	args = ap.parse_args()

	return args.source, args.target, args.reverse, args.eyes_diff_id


class GUI(Tk):
	def __init__(self, *args, **kw):
		super().__init__(*args, **kw)
		self.source = None
		self.target = None
		self.flatten = None
		self.eyes_diff_id = None

		self.frame = Frame(self)
		self.frame.pack(fill=BOTH, expand=YES)

		self.source_lbl = Label(self.frame, text="Source:")
		self.source_lbl.grid(column=0, row=0, sticky='w')
		self.source_txt = Entry(self.frame, width=60)
		self.source_txt.insert(END, SRC_DIR)
		self.source_txt.grid(column=1, row=0)
		self.source_button = Button(self.frame, text="Browse", command=self.browse_source)
		self.source_button.grid(column=2, row=0)

		self.target_lbl = Label(self.frame, text="Destination:")
		self.target_lbl.grid(column=0, row=1, sticky='w')
		self.target_txt = Entry(self.frame, width=60)
		self.target_txt.insert(END, TGT_DIR)
		self.target_txt.grid(column=1, row=1)
		self.target_button = Button(self.frame, text="Browse", command=self.browse_target)
		self.target_button.grid(column=2, row=1)

		self.flatten_var = IntVar()
		self.flatten_var.set(0)
		self.flatten_rad1 = Radiobutton(self.frame, text="Groupy by ID", value=0, variable=self.flatten_var, command=self._flatten_selection_changed)
		self.flatten_rad1.grid(column=0, row=2)
		self.flatten_rad2 = Radiobutton(self.frame, text="Flatten", value=1, variable=self.flatten_var, command=self._flatten_selection_changed)
		self.flatten_rad2.grid(column=1, row=2)

		self.chk_frame = Frame(self.frame)
		self.chk_frame.grid(column=0, row=3, columnspan=3, sticky='w')
		self.edi_var = IntVar()
		self.edi_var.set(0)
		self.edi_chk = Checkbutton(self.chk_frame, text="Subjects' eyes are different IDs", variable = self.edi_var)
		self.edi_chk.grid(column=0, row=0, sticky='w')

		self.ok_button = Button(self.frame, text="OK", command=self.ok)
		self.ok_button.grid(column=1, row=5)
		self.ok_button.focus()

	def browse_source(self):
		self._browse(self.source_txt)

	def browse_target(self):
		self._browse(self.target_txt)

	def _browse(self, target_txt):
		dir = filedialog.askdirectory(parent=self, initialdir=EYEZ)
		if dir:
			_set_entry_text(target_txt, dir)

	def _flatten_selection_changed(self):
		self.edi_chk.config(state=DISABLED if self.flatten_var.get() else NORMAL)

	def ok(self):
		self.source = self.source_txt.get()
		self.target = self.target_txt.get()
		self.flatten = bool(self.flatten_var.get())
		self.eyes_diff_id = bool(self.edi_var.get())
		self.destroy()

	# Support for unpacking arguments
	def __iter__(self):
		return iter((self.source, self.target, self.flatten, self.eyes_diff_id))


def _set_entry_text(entry, txt):
	entry.delete(0, END)
	entry.insert(END, txt)


if __name__ == '__main__':
	# If CLI arguments, read them
	if len(sys.argv) > 1:
		args = process_command_line_options()

	# Otherwise get the options from a GUI
	else:
		args = GUI()
		args.mainloop()
		# If GUI was exited but not with the OK button
		if not args.source:
			sys.exit(0)

	group_by_id(*args)
