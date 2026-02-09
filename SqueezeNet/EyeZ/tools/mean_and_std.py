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

# Import whatever else is needed
from matej.math import RunningStats
import numpy as np
from PIL import Image
import re


# Constants
IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')
CHANNELS = 'RGB'  # Use only 'RGB' or 'RGBA', anything else requires fixing
VALID_RE = {
	'SBVPI': re.compile(r'(?P<id>\d+)(?P<eye>[LR])_(?P<gaze>[lrsu])_(?P<n>\d+)'),
	'mSBVPI': re.compile(r'(?P<id>\d+)_(?P<phone>\d+)(?P<light>[nip])_(?P<eye>[LR])(?P<gaze>[lrsu])_(?P<n>\d+)')  # COPY THIS FROM SOMEWHERE ELSE, THIS ONE IGNORES _bad IMAGES
}


# Default values
SRC_DIR = os.path.join(EYEZ, 'mSBVPI', 'colour_transfered')


class Args:
	def __init__(self):
		self.source = SRC_DIR
		self.pixelwise = True
		self.float = False
		self.kw = DotDict()

	# Support for *-unpacking arguments
	def __iter__(self):
		return iter((self.source, self.pixelwise))

	# Support for **-unpacking arguments
	def __getitem__(self, key):
		return self.kw[key]

	# See above
	def keys(self):
		return self.kw.keys()


# TODO: What if images are grayscale?
def calculate_mean_and_std(args):
	if not os.path.isdir(args.source):
		raise ValueError(f"{args.source} is not a directory.")

	source_fs = [os.path.join(root, fname) for root, _, fnames in os.walk(args.source) for fname in fnames if _match(fname)]

	divisor = 255. if args.float else 1.
	if args.pixelwise:
		# TODO: Parallelise when RunningStats is thread-safe
		stats = {colour: RunningStats() for colour in CHANNELS}
		for source in source_fs:
			_process_image_pixelwise(source, stats)
		print(f"\u03BC: {[stats[colour].mean / divisor for colour in CHANNELS]}")
		print(f"\u03C3: {[stats[colour].std / divisor for colour in CHANNELS]}")

	else:
		means, vars = zip(*Parallel(n_jobs=-1)(
			delayed(_process_image)(source)
			for source in source_fs
		))
		means = np.array(means)
		vars = np.array(vars)
		print(f"\u03BC: {[means[..., c].mean() / divisor for c in range(len(CHANNELS))]}")
		# Law of total variance (see https://stackoverflow.com/questions/58666796/why-are-my-two-methods-of-calculating-image-standard-deviation-returning-differe)
		print(f"\u03C3: {[np.sqrt(vars[..., c].mean() + means[..., c].var()) / divisor for c in range(len(CHANNELS))]}")



def _process_image(source_f):
	print(f"Processing {os.path.basename(source_f)}")
	img = np.array(Image.open(source_f).convert(CHANNELS))
	return img.mean(axis=(0,1)), img.var(axis=(0,1))


def _process_image_pixelwise(source_f, stats):
	print(f"Processing {os.path.basename(source_f)}")
	img = np.array(Image.open(source_f).convert(CHANNELS))
	for c, colour in enumerate(CHANNELS):
		stats[colour].update(img[..., c].flatten())


def _match(f, strict=False):
	bname, ext = os.path.splitext(os.path.basename(f))
	if not ext.lower() in IMG_EXTS:
		return None
	for regex in VALID_RE.values():
		match = regex.fullmatch(bname) if strict else regex.match(bname)
		if match:
			return match
	return None


def process_command_line_options():
	args = Args()

	ap = argparse.ArgumentParser(description="Calculate means and averages of images in a directory.")
	ap.add_argument('source', type=str, nargs='?', default=args.source, help="directory to read images from")
	ap.add_argument('-f', '--float', action='store_true', help="use range 0–1 instead of 0–255")
	ap.add_argument('-i', '--image-wise', action='store_false', dest='pixelwise', help="compute the std of each image then average the computed values")
	ap.parse_args(namespace=args)

	return args


class GUI(Tk):
	def __init__(self, *args, **kw):
		super().__init__(*args, **kw)
		self.args = None

		self.frame = Frame(self)
		self.frame.pack(fill=BOTH, expand=YES)

		# In grid(), column default is 0, but row default is first empty row. So only ever omit the column argument!
		row = 0
		self.source_lbl = Label(self.frame, text="Source:")
		self.source_lbl.grid(column=0, row=row, sticky='w')
		self.source_txt = Entry(self.frame, width=60)
		self.source_txt.insert(END, SRC_DIR)
		self.source_txt.grid(column=1, row=row)
		self.source_btn = Button(self.frame, text="Browse", command=self.browse_source)
		self.source_btn.grid(column=2, row=row)

		row += 1
		self.pixel_var = BooleanVar()
		self.pixel_var.set(True)
		self.pixel_rad = Radiobutton(self.frame, text="Pixel-wise", value=True, variable=self.pixel_var)
		self.pixel_rad.grid(column=0, row=row)
		self.image_rad = Radiobutton(self.frame, text="Image-wise", value=False, variable=self.pixel_var)
		self.image_rad.grid(column=1, row=row)

		row += 1
		self.range_var = BooleanVar()
		self.range_var.set(False)
		self.int_rad = Radiobutton(self.frame, text="0–255", value=False, variable=self.range_var)
		self.int_rad.grid(column=0, row=row)
		self.float_rad = Radiobutton(self.frame, text="0–1", value=True, variable=self.range_var)
		self.float_rad.grid(column=1, row=row)

		row += 1
		self.extra_frame = ExtraFrame(self.frame)
		self.extra_frame.grid(row=row, columnspan=3, sticky='w')

		row += 1
		self.ok_btn = Button(self.frame, text="OK", command=self.ok)
		self.ok_btn.grid(column=1, row=row)
		self.ok_btn.focus()

	def browse_source(self):
		self._browse_dir(self.source_txt)

	def _browse_dir(self, target_txt):
		new_entry = filedialog.askdirectory(parent=self, initialdir=target_txt.get())
		if new_entry:
			_set_entry_text(target_txt, new_entry)

	def _browse_file(self, target_txt, exts=None):
		if exts:
			new_entry = filedialog.askopenfilename(parent=self, filetypes=exts, initialdir=os.path.dirname(target_txt.get()))
		else:
			new_entry = filedialog.askopenfilename(parent=self, initialdir=os.path.dirname(target_txt.get()))
		if new_entry:
			_set_entry_text(target_txt, new_entry)

	def ok(self):
		self.args = Args()
		self.args.source = self.source_txt.get()
		self.args.pixelwise = self.pixel_var.get()
		self.args.float = self.range_var.get()
		self.args.extra = {kw.key_txt.get(): kw.value_txt.get() for kw in self.extra_frame.pairs if kw.key_txt.get()}
		self.destroy()


class ExtraFrame(Frame):
	def __init__(self, *args, **kw):
		super().__init__(*args, **kw)
		self.pairs = []

		self.key_lbl = Label(self, text="Key", anchor='w')
		self.val_lbl = Label(self, text="Value", anchor='w')

		self.add_btn = Button(self, text="+", command=self.add_pair)
		self.add_btn.grid()

	def add_pair(self):
		pair_frame = KWFrame(self, pady=2)
		self.pairs.append(pair_frame)
		pair_frame.grid(row=len(self.pairs))
		self.update_labels_and_button()

	def update_labels_and_button(self):
		if self.pairs:
			self.key_lbl.grid(column=0, row=0, sticky='w')
			self.val_lbl.grid(column=1, row=0, sticky='w')
		else:
			self.key_lbl.grid_remove()
			self.val_lbl.grid_remove()
		self.add_btn.grid(row=len(self.pairs) + 1)


class KWFrame(Frame):
	def __init__(self, *args, **kw):
		super().__init__(*args, **kw)

		self.key_txt = Entry(self, width=30)
		self.key_txt.grid(column=0, row=0)

		self.value_txt = Entry(self, width=30)
		self.value_txt.grid(column=1, row=0)

		self.remove_btn = Button(self, text="-", command=self.remove)
		self.remove_btn.grid(column=2, row=0)

	def remove(self):
		i = self.master.pairs.index(self)
		del self.master.pairs[i]
		for pair in self.master.pairs[i:]:
			pair.grid(row=pair.grid_info()['row'] - 1)
		self.master.update_labels_and_button()
		self.destroy()


def _set_entry_text(entry, txt):
	entry.delete(0, END)
	entry.insert(END, txt)


if __name__ == '__main__':
	# If CLI arguments, read them
	if len(sys.argv) > 1:
		args = process_command_line_options()

	# Otherwise get the options from a GUI
	else:
		gui = GUI()
		gui.mainloop()
		args = gui.args
		# If GUI was exited but not with the OK button
		if not args:
			sys.exit(0)

	calculate_mean_and_std(args)
