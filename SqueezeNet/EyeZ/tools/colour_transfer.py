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
from color_transfer import color_transfer
import cv2


# Constants
IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')
CHANNELS = ('sclera', 'periocular', 'iris', 'pupil', 'canthus', 'eyelashes')
VALID_RE = {
	'SBVPI': re.compile(r'(?P<id>\d+)(?P<eye>[LR])_(?P<gaze>[lrsu])_(?P<n>\d+)'),
	'mSBVPI': re.compile(r'(?P<id>\d+)_(?P<phone>\d+)(?P<light>[nip])_(?P<eye>[LR])(?P<gaze>[lrsu])_(?P<n>(\d+)|(bad))')
}


# Default values
SRC_DIR = EYEZ/'mSBVPI/flat'
TGT_DIR = EYEZ/'mSBVPI/colour_transfered'
REF_IMG = EYEZ/'SBVPI/SBVPI/1/1L_l_1.jpg'


def colour_transfer(source_dir, target_dir, ref_f, overwrite=True, clip=True, preserve=False):
	if not os.path.isdir(source_dir):
		raise ValueError(f"{source_dir} is not a directory.")
	if not os.path.isfile(ref_f):
		raise ValueError(f"{ref_f} is not a file.")

	# Keep the same dir tree structure
	source_fs = [os.path.join(root, fname) for root, _, fnames in os.walk(source_dir) for fname in fnames if _match(fname)]
	target_fs = [os.path.join(target_dir, os.path.relpath(f, source_dir)) for f in source_fs]

	print(target_fs)
	return

	# If we're not overwriting, we need to filter out existing files
	# See https://stackoverflow.com/questions/17995302/filtering-two-lists-simultaneously
	if not overwrite:
		source_fs, target_fs = zip(*((source_f, target_f) for source_f, target_f in zip(source_fs, target_fs) if os.path.isfile(target_f)))

	# Make necessary dirs so we don't run into 'path does not exist' errors
	for target_f in target_fs:
		os.makedirs(os.path.dirname(target_f), exist_ok=True)

	ref_img = cv2.imread(ref_f)
	Parallel(n_jobs=-1)(
		delayed(_process_image)(source, target, ref_img, clip, preserve)
		for source, target in zip(source_fs, target_fs)
	)


def _process_image(source_f, target_f, ref_img, clip, preserve):
	print(f"Processing {os.path.basename(source_f)}")
	img = cv2.imread(source_f)
	cv2.imwrite(target_f, color_transfer(ref_img, img, clip=clip, preserve_paper=preserve))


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
	ap = argparse.ArgumentParser(description="Transfer colour distribution from reference image to selected images.")
	ap.add_argument('source', type=str, nargs='?', default=SRC_DIR, help="directory to read images from")
	ap.add_argument('target', type=str, nargs='?', default=TGT_DIR, help="directory to save colour-transfered images to")
	ap.add_argument('ref', type=str, nargs='?', default=REF_IMG, help="reference image for colour distribution")
	ap.add_argument('-c', '--no-clip', action='store_false', dest='clip', help="np.clip will use min-max scaling instead of scaling L*a*b* values before final conversion to BGR")
	ap.add_argument('-o', '--no-overwrite', action='store_false', dest='overwrite', help="will not overwrite files that already exist in destination")
	ap.add_argument('-p', '--preserve', action='store_true', help="make color transfer strictly follow methodology from original paper")
	args = ap.parse_args()

	return args.source, args.target, args.ref, args.overwrite, args.clip, args.preserve


class GUI(Tk):
	def __init__(self, *args, **kw):
		super().__init__(*args, **kw)
		self.source = None
		self.target = None
		self.ref = None
		self.overwrite = None
		self.clip = None
		self.preserve = None
		self.extra = None

		self.frame = Frame(self)
		self.frame.pack(fill=BOTH, expand=YES)

		row = 0
		self.source_lbl = Label(self.frame, text="Source:")
		self.source_lbl.grid(column=0, row=row, sticky='w')
		self.source_txt = Entry(self.frame, width=60)
		self.source_txt.insert(END, SRC_DIR)
		self.source_txt.grid(column=1, row=row)
		self.source_button = Button(self.frame, text="Browse", command=self.browse_source)
		self.source_button.grid(column=2, row=row)

		row += 1
		self.target_lbl = Label(self.frame, text="Destination:")
		self.target_lbl.grid(column=0, row=row, sticky='w')
		self.target_txt = Entry(self.frame, width=60)
		self.target_txt.insert(END, TGT_DIR)
		self.target_txt.grid(column=1, row=row)
		self.target_button = Button(self.frame, text="Browse", command=self.browse_target)
		self.target_button.grid(column=2, row=row)

		row += 1
		self.ref_lbl = Label(self.frame, text="Reference:")
		self.ref_lbl.grid(column=0, row=row, sticky='w')
		self.ref_txt = Entry(self.frame, width=60)
		self.ref_txt.insert(END, REF_IMG)
		self.ref_txt.grid(column=1, row=row)
		self.ref_button = Button(self.frame, text="Browse", command=self.browse_ref)
		self.ref_button.grid(column=2, row=row)

		row += 1
		self.chk_frame = Frame(self.frame)
		self.chk_frame.grid(column=0, row=row, columnspan=3, sticky='w')
		self.ow_var = BooleanVar()
		self.ow_var.set(True)
		self.ow_chk = Checkbutton(self.chk_frame, text="Overwrite", variable = self.ow_var)
		self.ow_chk.grid(column=0, row=0, sticky='w')
		self.clip_var = BooleanVar()
		self.clip_var.set(True)
		self.clip_chk = Checkbutton(self.chk_frame, text="Scale L*a*b before final conversion to BGR", variable = self.clip_var)
		self.clip_chk.grid(column=0, row=1, sticky='w')
		self.pres_var = BooleanVar()
		self.pres_var.set(False)
		self.pres_chk = Checkbutton(self.chk_frame, text="Preserve methodology from original paper", variable = self.pres_var)
		self.pres_chk.grid(column=0, row=2, sticky='w')

		row += 1
		self.ok_button = Button(self.frame, text="OK", command=self.ok)
		self.ok_button.grid(column=1, row=row)
		self.ok_button.focus()

	def browse_source(self):
		self._browse_dir(self.source_txt)

	def browse_target(self):
		self._browse_dir(self.target_txt)

	def browse_ref(self):
		self._browse_file(self.ref_txt, (("Images", ' '.join(IMG_EXTS)),))

	def _browse_dir(self, target_txt):
		new_entry = filedialog.askdirectory(parent=self, initialdir=target_txt.get())
		if new_entry:
			self._set_entry_text(target_txt, new_entry)

	def _browse_file(self, target_txt, exts=None):
		if exts:
			new_entry = filedialog.askopenfilename(parent=self, filetypes=exts, initialdir=os.path.dirname(target_txt.get()))
		else:
			new_entry = filedialog.askopenfilename(parent=self, initialdir=os.path.dirname(target_txt.get()))
		if new_entry:
			self._set_entry_text(target_txt, new_entry)

	@staticmethod
	def _set_entry_text(entry, txt):
		entry.delete(0, END)
		entry.insert(END, txt)

	def ok(self):
		self.source = self.source_txt.get()
		self.target = self.target_txt.get()
		self.ref = self.ref_txt.get()
		self.overwrite = self.ow_var.get()
		self.clip = self.clip_var.get()
		self.preserve = self.pres_var.get()
		self.destroy()

	# Support for *-unpacking arguments
	def __iter__(self):
		return iter((self.source, self.target, self.ref, self.overwrite, self.clip, self.preserve))

	# Support for **-unpacking arguments
	def __getitem__(self, key):
		return self.extra[key]

	# See above
	def keys(self):
		return self.extra.keys()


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

	colour_transfer(*args)
