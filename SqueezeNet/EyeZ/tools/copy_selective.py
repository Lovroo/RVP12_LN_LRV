#!/usr/bin/env python3

# Always import these
import argparse
from ast import literal_eval
from functools import partial
from joblib.parallel import Parallel, delayed
from matej.argparse import StoreDictPairsAction
from matej.callable import make_module_callable
from matej.collections import DotDict, ensure_iterable
from matej.gui.tkinter import ToolTip
from matej.parallel import tqdm_joblib
import os
from pathlib import Path
import platform
import sys
from tkinter import *
from tkinter.colorchooser import askcolor
import tkinter.filedialog as filedialog
from tqdm import tqdm

# If you need EYEZ
ROOT = Path(__file__).absolute().parent.parent
if str(ROOT) not in sys.path:
	sys.path.append(str(ROOT))
from eyez.utils import EYEZ

# Import whatever else is needed
import re
import shutil


# Constants
IMG_EXTS = '.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff'
F_VALID_RE = {
	'SBVPI': re.compile(r'(?P<id>\d+)(?P<eye>[LR])_(?P<gaze>[lrsu])_(?P<n>\d+)'),
	'MOBIUS': re.compile(r'(?P<id>\d+)_(?P<phone>\d+)(?P<light>[nip])_(?P<eye>[LR])(?P<gaze>[lrsu])_(?P<n>(\d+)|(bad))'),
    'SMD': re.compile(r'.*')
}
D_VALID_RE = {
	'SBVPI': re.compile(r'(?P<id>\d+)_(?P<eye>[LR])'),
	'MOBIUS': re.compile(r'(?P<id>\d+)')
}


class Main(DotDict):
	#TEMPLATE: Default argument values
	def __init__(self):
		# These are added to argument parser and GUI automatically
		# argument name: (default value, help)
		self._paths = {
			'source': (EYEZ/'SBVPI/SBVPI', "Directory to copy files from"),
			'target': (EYEZ/'SBVPI/SBVPI_filtered', "Directory to write files to"),
			'filter': (EYEZ/'Segmentation/SIP/Datasets/SBVPI Sclera Iris Pupil', "Directory to read filter filenames from")
		}
		# argument name: (default value, help, possible argument flags like -o, --overwrite)
		self._bools = {
			'dir': (False, "Copy/filter directories rather than files", '-d', '--dir', '--dirs', '--dir-mode'),
			'invert': (False, "Invert filter", '-i', '--invert'),
			'partial': (False, "Allow partial filter match", '-p', '--partial'),
			'flatten': (False, "Flatten directory tree structure", '-f', '--flatten'),
			'overwrite': (True, "Overwrite files that already exist in destination", '-o', '--overwrite')
		}
		for attr, (value, *_) in {**self._paths, **self._bools}.items():
			self[attr] = value

		# Other arguments (you'll have to manually add these to the argument parser and GUI)
		#self.argname = default value

		# Extra keyword arguments
		self.extra = DotDict()

	def __str__(self):
		return str(self.args())

	def args(self):
		return {k: v for k, v in self.items() if not k.startswith('_')}

	def __call__(self, *args, **kw):
		# Paths can be passed as varargs (without explicit names)
		kw.update(dict(zip(self._paths, map(Path, args))))

		# Update with passed parameters
		for arg, value in list(kw.items()):
			if arg in self:
				self[arg] = value
				del kw[arg]
		self.extra.update(kw)

		#TEMPLATE: From here on is the main code
		# Check for necessary existing directories
		if not self.source.is_dir():
			raise ValueError(f"{self.source} is not a directory.")
		if not self.filter.is_dir():
			raise ValueError(f"{self.filter} is not a directory.")

		# Filter out bad files
		source_fs = [Path(root)/fname for root, dirs, fnames in os.walk(self.source) for fname in (dirs if self.dir else fnames) if self._match(fname)]

		# Filter out names not in filter (or in filter if inverted)
		filter_names = {Path(fname).stem for _, dirs, fnames in os.walk(self.filter) for fname in (dirs if self.dir else fnames) if self._match(fname)}
		source_fs = [f for f in source_fs if self._should_keep(f.stem, filter_names)]

		# Handle tree structure flattening
		if self.flatten:
			target_fs = [self.target/f.name for f in source_fs]
		else:
			target_fs = [self.target/f.relative_to(self.source) for f in source_fs]

		# If we're not overwriting, we need to filter out existing files
		# See https://stackoverflow.com/questions/17995302/filtering-two-lists-simultaneously
		if not self.overwrite:
			source_fs, target_fs = zip(*((source_f, target_f) for source_f, target_f in zip(source_fs, target_fs) if not target_f.is_file()))

		# Make necessary dirs so we don't run into 'path does not exist' errors
		for target_f in target_fs:
			target_f.parent.mkdir(parents=True, exist_ok=True)

		# with tqdm(desc="Processing", total=len(source_fs), leave=False) as progress_bar, tqdm_joblib(progress_bar):
		# 	Parallel(n_jobs=-1)(
		# 		delayed(self._process_image)(source_f, target_f, progress_bar if platform.system().lower() != 'windows' else None)
		# 		for source_f, target_f in zip(source_fs, target_fs)
		# 	)
		Parallel(n_jobs=-1)(
			delayed(self._process_image)(source_f, target_f)
			for source_f, target_f in zip(source_fs, target_fs)
		)

	def _process_image(self, source_f, target_f, progress_bar=None):
		if progress_bar:
			progress_bar.set_postfix(file=source_f.name)
		if self.dir:
			shutil.copytree(source_f, target_f)
		else:
			shutil.copy(source_f, target_f)

	def _match(self, f):
		f = Path(f)
		if not self.dir and f.suffix.lower() not in self.extra.get('valid_exts', IMG_EXTS):
			return None
		for regex in (D_VALID_RE if self.dir else F_VALID_RE).values():
			match = regex.fullmatch(f.stem) if self.extra.get('strict_match', False) else regex.match(f.stem)
			if match:
				return match
		return None

	def _should_keep(self, bname, filter_names):
		if self.partial:
			valid_re = D_VALID_RE if self.dir else F_VALID_RE
			filter_names = {regex.match(filter).group() for filter in filter_names for regex in valid_re.values() if regex.match(filter)}
			found = any(regex.match(bname) and regex.match(bname).group() in filter_names for regex in valid_re.values())
		else:
			found = bname in filter_names
		return found != self.invert

	#TEMPLATE: CLI arguments (don't need to touch this if you only have paths and bool arguments)
	def process_command_line_options(self):
		self._ap = argparse.ArgumentParser(description="Copy files selectively to a new directory.")
		for attr, (_, help) in self._paths.items():
			self._ap.add_argument(attr, type=Path, nargs='?', default=getattr(self, attr), help=help.lower())
		for attr, (_, help, *flags) in self._bools.items():
			self._add_bool_arg(*flags, default=getattr(self, attr), help=help.lower())
		self._ap.add_argument('--gui', dest='_force_gui', action='store_true', help="force GUI (while keeping existing arguments)")
		self._ap.add_argument('-e', '--extra', default=self.extra, nargs='+', action=StoreDictPairsAction, help="any extra keyword-value argument pairs")
		self._ap.parse_args(namespace=self)

		if self._force_gui:
			return self.gui()
		return True

	# With this approach you can't combine flags like -of (you have to use -o -f instead)
	def _add_bool_arg(self, *args, default=False, help=None):
		if len(args) < 1:
			raise ValueError("Need at least one argument name")
		name = next((arg for arg in args if len(arg) > 2 and arg[:2] == '--'), args[0]).strip('-')

		no_f = lambda arg: '--no-' + arg.strip('-') if len(arg) > 2 and arg[:2] == '--' else None
		str_to_bool = lambda s: s.lower() in {'true', 'yes', 't', 'y', '1'}

		group = self._ap.add_mutually_exclusive_group()
		group.add_argument(*args, dest=name, nargs='?', default=default, const=True, type=str_to_bool, help=help)
		group.add_argument(*filter(None, map(no_f, args)), dest=name, action='store_false', help="do not " + help)

	def gui(self):
		gui = GUI(self)
		gui.mainloop()
		return gui.ok


class GUI(Tk):
	#TEMPLATE: GUI for arguments (don't need to touch this if you only have paths and bool arguments)
	def __init__(self, argspace, *args, **kw):
		super().__init__(*args, **kw)
		self.args = argspace
		self.ok = False

		frame = Frame(self)
		frame.pack(fill=BOTH, expand=YES)

		# In grid(), column default is 0, but row default is first empty row.
		row = 0
		self.path_vars = {}
		for path_attr, (_, help) in self.args._paths.items():
			lbl = Label(frame, text=f"{path_attr.title()}:")
			lbl.grid(column=0, row=row, sticky='w')
			self.path_vars[path_attr] = PathVar(value=getattr(self.args, path_attr))
			txt = Entry(frame, width=60, textvariable=self.path_vars[path_attr])
			txt.grid(column=1, row=row)
			btn = Button(frame, text="Browse", command=partial(self._browse_dir, self.path_vars[path_attr]))
			btn.grid(column=2, row=row)
			ToolTip(lbl, help)
			ToolTip(txt, help)
			ToolTip(btn, help)
			row += 1

		chk_frame = Frame(frame)
		chk_frame.grid(row=row, columnspan=3, sticky='w')
		self.bool_vars = {}
		for bool_attr, (_, help, *_) in self.args._bools.items():
			self.bool_vars[bool_attr] = BooleanVar(value=getattr(self.args, bool_attr))
			if len(help) <= 80:
				chk = Checkbutton(chk_frame, text=help, variable=self.bool_vars[bool_attr])
			else:
				chk = Checkbutton(chk_frame, text=bool_attr.title(), variable=self.bool_vars[bool_attr])
				ToolTip(chk, help)
			chk.grid(sticky='w')
		row += 1

		self.extra_frame = ExtraFrame(frame)
		for key, value in self.args.extra.items():
			self.extra_frame.add_pair(key, str(value))
		self.extra_frame.grid(row=row, columnspan=3, sticky='w')
		row += 1

		ok_btn = Button(frame, text="OK", command=self.confirm)
		ok_btn.grid(column=1, row=row)
		ok_btn.focus()

	def _browse_dir(self, target_var):
		init_dir = target_var.get()
		while not init_dir.is_dir():
			init_dir = init_dir.parent

		new_entry = filedialog.askdirectory(parent=self, initialdir=init_dir)
		if new_entry:
			target_var.set(new_entry)

	def _browse_file(self, target_var, exts=None):
		init_dir = target_var.get().parent
		while not init_dir.is_dir():
			init_dir = init_dir.parent

		if exts:
			new_entry = filedialog.askopenfilename(parent=self, filetypes=exts, initialdir=init_dir)
		else:
			new_entry = filedialog.askopenfilename(parent=self, initialdir=init_dir)

		if new_entry:
			target_var.set(new_entry)

	#TEMPLATE: Setting arguments from GUI
	def confirm(self):
		for path_attr, var in self.path_vars.items():
			self.args[path_attr] = var.get()
		for bool_attr, var in self.bool_vars.items():
			self.args[bool_attr] = var.get()

		self.args.extra.clear()
		for kw in self.extra_frame.pairs:
			key, value = kw.key_txt.get(), kw.value_txt.get()
			if key:
				d = self.args if key in self.args else self.args.extra
				try:
					d[key] = literal_eval(value)
				except ValueError:
					d[key] = value

		self.ok = True
		self.destroy()


class PathVar(Variable):
	def __init__(self, *args, value=None, **kw):
		super().__init__(*args, value=Path(value), **kw)

	def get(self):
		return Path(super().get())

	def set(self, value):
		return super().set(Path(value))


class ExtraFrame(Frame):
	def __init__(self, *args, **kw):
		super().__init__(*args, **kw)
		self.pairs = []

		self.key_lbl = Label(self, width=30, text="Key", anchor='w')
		self.value_lbl = Label(self, width=30, text="Value", anchor='w')

		self.add_btn = Button(self, text="+", command=self.add_pair)
		self.add_btn.grid()
		ToolTip(self.add_btn, "Add a new key-value pair")

	def add_pair(self, key="", value=""):
		pair_frame = KWFrame(self, pady=2, key=key, value=value)
		self.pairs.append(pair_frame)
		pair_frame.grid(row=len(self.pairs), columnspan=3, sticky='w')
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
	def __init__(self, *args, key="", value="", **kw):
		super().__init__(*args, **kw)

		key_txt = Entry(self, width=30)
		key_txt.insert(0, key)
		key_txt.grid(column=0, row=0, sticky='w')

		value_txt = Entry(self, width=30)
		value_txt.insert(0, value)
		value_txt.grid(column=1, row=0, sticky='w')

		remove_btn = Button(self, text="-", command=self.remove)
		remove_btn.grid(column=2, row=0)
		ToolTip(remove_btn, "Remove this key-value pair")

	def remove(self):
		i = self.master.pairs.index(self)
		del self.master.pairs[i]
		for pair in self.master.pairs[i:]:
			pair.grid(row=pair.grid_info()['row'] - 1)
		self.master.update_labels_and_button()
		self.destroy()


if __name__ == '__main__':
	main = Main()

	# If CLI arguments, read them
	if len(sys.argv) > 1:
		if not main.process_command_line_options():
			# If CLI arguments weren't processed successfully, exit
			sys.exit(0)

	# Otherwise get them from a GUI
	else:
		if not main.gui():
			# If GUI was cancelled, exit
			sys.exit(0)

	main()

else:
	# Make module callable (python>=3.5)
	make_module_callable(__name__, Main())
