#!/usr/bin/env python3

# Always import these
import os
import sys
from pathlib import Path
from ast import literal_eval
from matej.collections import DotDict, ensure_iterable
from matej.callable import make_module_callable
from matej.parallel import tqdm_joblib
import argparse
from tkinter import *
from tkinter.colorchooser import askcolor
import tkinter.filedialog as filedialog
from joblib.parallel import Parallel, delayed
from tqdm import tqdm

# If you need EYEZ
ROOT = Path(__file__).absolute().parent.parent
if str(ROOT) not in sys.path:
	sys.path.append(str(ROOT))
from eyez.utils import EYEZ

# Import whatever else is needed
import numpy as np
from PIL import Image


# Constants
IMG_EXTS = '.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff'
VALID_RE = {
	'SBVPI': re.compile(r'(?P<id>\d+)(?P<eye>[LR])_(?P<gaze>[lrsu])_(?P<n>\d+)'),
	'MOBIUS': re.compile(r'(?P<id>\d+)_(?P<phone>\d+)(?P<light>[nip])_(?P<eye>[LR])(?P<gaze>[lrsu])_(?P<n>(\d+)|(bad))')
}


class Main:
	def __init__(self, *args, **kw):
		# Default values
		self.source = EYEZ/'Segmentation/Sclera/Results/Temp/GT'
		self.target = EYEZ/'Segmentation/Sclera/Results/Temp/Predictions'
		self.min_white_noise = 80
		self.max_black_noise = 180

		# Which arguments can be passed as varargs (without explicit names)
		kw.update(dict(zip(('source', 'target', 'filter'), args)))

		# Update with passed parameters
		for arg, value in list(kw.items()):
			if hasattr(self, arg):
				setattr(self, arg, value)
				del kw[arg]

		# Extra keyword arguments
		self.extra = DotDict(**kw)

	def __str__(self):
		return str(vars(self))

	def __call__(self):
		if not self.source.is_dir():
			raise ValueError(f"{self.source} is not a directory.")

		exts = self.extra.get('valid_exts', IMG_EXTS)
		strict = self.extra.get('strict_match', False)

		# Filter out bad files
		source_fs = [Path(root)/fname for root, _, fnames in os.walk(self.source) for fname in fnames if self._match(fname, strict, exts)]

		# Handle tree structure keeping
		if self.extra.get('keep_structure', True):
			target_fs = [self.target/f.relative_to(self.source) for f in source_fs]
		else:
			target_fs = [self.target/f.name for f in source_fs]

		# If we're not overwriting, we need to filter out existing files
		# See https://stackoverflow.com/questions/17995302/filtering-two-lists-simultaneously
		if not self.extra.get('overwrite', True):
			source_fs, target_fs = zip(*((source_f, target_f) for source_f, target_f in zip(source_fs, target_fs) if target_f.is_file()))

		# Make necessary dirs so we don't run into 'path does not exist' errors
		for target_f in target_fs:
			target_f.parent.mkdir(parents=True, exist_ok=True)

		with tqdm_joblib(tqdm(desc="Processing", total=len(source_fs))) as progress_bar:
			Parallel(n_jobs=-1)(
				delayed(self._process_image)(source_f, target_f, progress_bar)
				for source_f, target_f in zip(source_fs, target_fs)
			)

	def _process_image(self, source_f, target_f, progress_bar=None):
		if progress_bar:
			progress_bar.set_postfix(file=source_f.name)

		img = np.array(Image.open(source_f).convert('L'))
		img[img == 0] = np.random.randint(0, 160, (img == 0).sum())
		img[img == 255] = np.random.randint(100, 256, (img == 255).sum())
		img = Image.fromarray(img)
		img.save(target_f)

	@staticmethod
	def _match(f, strict, valid_exts):
		f = Path(f)
		if not f.suffix.lower() in valid_exts:
			return None
		for regex in VALID_RE.values():
			match = regex.fullmatch(f.stem) if strict else regex.match(f.stem)
			if match:
				return match
		return None

	@staticmethod
	def _should_keep(bname, filter_names, partial, invert):
		if partial:
			filter_names = {regex.match(filter).group() for filter in filter_names for regex in VALID_RE.values() if regex.match(filter)}
			found = any(regex.match(bname) and regex.match(bname).group() in filter_names for regex in VALID_RE.values())
		else:
			found = bname in filter_names
		return found != invert

	def process_command_line_options(self):
		ap = argparse.ArgumentParser(description="Fake predictions by adding noise to ground truth masks.")
		ap.add_argument('source', type=Path, nargs='?', help="directory with ground truth masks")
		ap.add_argument('target', type=Path, nargs='?', help="directory to write files to")
		ap.add_argument('-w', '--min-white-noise', type=int, help="minimum intensity of white noise")
		ap.add_argument('-b', '--max-black-noise', type=int, help="maximum intensity of black noise")
		ap.parse_known_args(namespace=self)

		ap = argparse.ArgumentParser(description="Extra keyword arguments.")
		ap.add_argument('--flatten', action='store_false', dest='keep_structure', help="flatten directory tree structure")
		ap.add_argument('--no-overwrite', action='store_false', dest='overwrite', help="do not overwrite files that already exist in destination")
		ap.add_argument('--strict-match', action='store_true', help="use strict matching in file name filtering")
		ap.add_argument('-e', '--extra', nargs=2, action='append', help="any extra keyword-value argument pairs")
		ap.parse_known_args(namespace=self.extra)

		if self.extra.extra:
			for key, value in self.extra.extra:
				try:
					self.extra[key] = literal_eval(value)
				except ValueError:
					self.extra[key] = value
			del self.extra['extra']

	def gui(self):
		gui = GUI(self)
		gui.mainloop()
		return gui.ok


class GUI(Tk):
	def __init__(self, argspace, *args, **kw):
		super().__init__(*args, **kw)
		self.args = argspace
		self.ok = False

		self.frame = Frame(self)
		self.frame.pack(fill=BOTH, expand=YES)

		# In grid(), column default is 0, but row default is first empty row.
		row = 0
		self.source_lbl = Label(self.frame, text="Source:")
		self.source_lbl.grid(column=0, row=row, sticky='w')
		self.source_txt = Entry(self.frame, width=60)
		self.source_txt.insert(END, self.args.source)
		self.source_txt.grid(column=1, row=row)
		self.source_btn = Button(self.frame, text="Browse", command=self.browse_source)
		self.source_btn.grid(column=2, row=row)

		row += 1
		self.target_lbl = Label(self.frame, text="Target:")
		self.target_lbl.grid(column=0, row=row, sticky='w')
		self.target_txt = Entry(self.frame, width=60)
		self.target_txt.insert(END, self.args.target)
		self.target_txt.grid(column=1, row=row)
		self.target_btn = Button(self.frame, text="Browse", command=self.browse_target)
		self.target_btn.grid(column=2, row=row)

		row += 1
		self.min_lbl = Label(self.frame, text="Min white noise:")
		self.min_lbl.grid(column=0, row=row, sticky='w')
		self.min_var = IntVar()
		self.min_spin = Spinbox(self.frame, from_=0, to=255, textvariable=self.min_var)
		self.min_spin.grid(column=1, row=row)
		self.min_var.set(self.args.min_white_noise)

		row += 1
		self.max_lbl = Label(self.frame, text="Max black noise:")
		self.max_lbl.grid(column=0, row=row, sticky='w')
		self.max_var = IntVar()
		self.max_spin = Spinbox(self.frame, from_=0, to=255, textvariable=self.max_var)
		self.max_spin.grid(column=1, row=row)
		self.max_var.set(self.args.max_black_noise)

		row += 1
		self.extra_frame = ExtraFrame(self.frame)
		self.extra_frame.grid(row=row, columnspan=3, sticky='w')

		row += 1
		self.ok_btn = Button(self.frame, text="OK", command=self.confirm)
		self.ok_btn.grid(column=1, row=row)
		self.ok_btn.focus()

	def browse_source(self):
		self._browse_dir(self.source_txt)

	def browse_target(self):
		self._browse_dir(self.target_txt)

	def _browse_dir(self, target_txt):
		init_dir = target_txt.get()
		while not os.path.isdir(init_dir):
			init_dir = os.path.dirname(init_dir)

		new_entry = filedialog.askdirectory(parent=self, initialdir=init_dir)
		if new_entry:
			_set_entry_text(target_txt, new_entry)

	def _browse_file(self, target_txt, exts=None):
		init_dir = os.path.dirname(target_txt.get())
		while not os.path.isdir(init_dir):
			init_dir = os.path.dirname(init_dir)

		if exts:
			new_entry = filedialog.askopenfilename(parent=self, filetypes=exts, initialdir=init_dir)
		else:
			new_entry = filedialog.askopenfilename(parent=self, initialdir=init_dir)

		if new_entry:
			_set_entry_text(target_txt, new_entry)

	def confirm(self):
		self.args.source = Path(self.source_txt.get())
		self.args.target = Path(self.target_txt.get())
		self.args.min_white_noise = self.min_var.get()
		self.args.max_black_noise = self.max_var.get()

		for kw in self.extra_frame.pairs:
			key, value = kw.key_txt.get(), kw.value_txt.get()
			if key:
				try:
					self.args.extra[key] = literal_eval(value)
				except ValueError:
					self.args.extra[key] = value

		self.ok = True
		self.destroy()


class ExtraFrame(Frame):
	def __init__(self, *args, **kw):
		super().__init__(*args, **kw)
		self.pairs = []

		self.key_lbl = Label(self, width=30, text="Key", anchor='w')
		self.value_lbl = Label(self, width=30, text="Value", anchor='w')

		self.add_btn = Button(self, text="+", command=self.add_pair)
		self.add_btn.grid()

	def add_pair(self):
		pair_frame = KWFrame(self, pady=2)
		self.pairs.append(pair_frame)
		pair_frame.grid(row=len(self.pairs), columnspan=3)
		self.update_labels_and_button()

	def update_labels_and_button(self):
		if self.pairs:
			self.key_lbl.grid(column=0, row=0, sticky='w')
			self.value_lbl.grid(column=1, row=0, sticky='w')
		else:
			self.key_lbl.grid_remove()
			self.value_lbl.grid_remove()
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
	main = Main()

	# If CLI arguments, read them
	if len(sys.argv) > 1:
		main.process_command_line_options()

	# Otherwise get them from a GUI
	else:
		if not main.gui():
			# If GUI was cancelled, exit
			sys.exit(0)

	main()

else:
	# Make module callable (python>=3.5)
	def _main(*args, **kw):
		Main(*args, **kw)()
	make_module_callable(__name__, _main)
