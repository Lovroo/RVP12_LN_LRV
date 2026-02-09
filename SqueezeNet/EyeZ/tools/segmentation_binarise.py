#!/usr/bin/env python3

# Always import these
from abc import abstractmethod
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
import numpy as np
from PIL import Image
import sklearn.metrics as skmetrics


# Constants
IMG_EXTS = '.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff'


class Main(DotDict):
	def __init__(self):
		#TEMPLATE: Automatic arguments. These are added to the argument parser and GUI automatically.
		self._automatic = dict(
			# Path arguments
			# argument=PathArg(default value, help, *filetypes)
			# Regarding filetypes: if directory, leave empty; if file but you don't want to give an extension list, use None; otherwise see https://stackoverflow.com/a/44403840/5769814
			source=PathArg(EYEZ/'Segmentation/Sclera/Results/2020 SSBC/Models/DeepLab/Predictions', "Directory with probabilistic intensity maps"),
			target=PathArg(EYEZ/'Segmentation/Sclera/Results/2020 SSBC/Models/DeepLab/Binarised', "Directory to save binary masks to"),
			gt=PathArg(EYEZ/'Segmentation/Sclera/Results/2020 SSBC/Sample GT', "Directory with (at least some) ground truth masks", gui_name="GT"),

			# Boolean arguments
			# argument=BoolArg(default value, help, *possible additional argument flags (--argument-name will be added automatically at the start if not present))
			# Note that this removes the ability to combine flags like -of (you have to use -o -f instead)
			overwrite=BoolArg(True, "Overwrite existing files", '-o'),
			flatten=BoolArg(False, "Flatten directory tree structure", '-f'),

			# Choice arguments
			# argument=ChoiceArg(default value, (choice1, choice2, ...), help, *argument flags, type=None)
			# If type not passed (or None), will try to infer (int -> float -> str)
			metric=ChoiceArg('None', ('F1', 'IoU', 'None'), "Metric to use for automatic threshold selection", '-m', '--threshold-selection'),

			# Single number arguments
			# argument=NumberArg(default value, (min, max, step), help, *argument flags, type=None, gui_type='spinbox')
			# If type not passed (or None), will try to infer (int -> float)
			threshold=NumberArg(.5, (0, 1, .01), "Binarisation threshold", '-t', gui_type='slider')
		)
		# Add all the above to argument list
		for attr, arg in self._automatic.items():
			self[attr] = arg.default

		#TEMPLATE: Other (manual) arguments. You'll have to manually add these to the argument parser and GUI.
		self.resize = None

		#TEMPLATE: Which arguments can be passed as varargs (paths are added by default)
		self._varargs = [attr for attr, arg in self._automatic.items() if isinstance(arg, PathArg)]
		#self._varargs.append(argument_name)

		# Extra keyword arguments
		self.extra = DotDict()

	def __str__(self):
		return str(self.args())

	def args(self):
		return {k: v for k, v in self.items() if not k.startswith('_')}

	##############################
	# Main code                  #
	##############################

	def __call__(self):
		#TEMPLATE: Insert your own main code here. You can access the arguments as self.argname
		# Check for necessary existing directories
		if not self.source.is_dir():
			raise ValueError(f"{self.source} is not a directory.")

		# Filter out bad files
		source_fs = [Path(root)/fname for root, _, fnames in os.walk(self.source) for fname in fnames if Path(fname).suffix in IMG_EXTS]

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

		# Determine threshold
		if self.metric.lower() != 'none':
			if not self.gt.is_dir():
				raise ValueError(f"{self.gt} is not a directory.")
			gt_fs = [Path(root)/fname for root, _, fnames in os.walk(self.gt) for fname in fnames if Path(fname).suffix in IMG_EXTS]
			with tqdm(desc="Loading GT info", total=len(gt_fs)) as progress_bar, tqdm_joblib(progress_bar):
				pred, gt = map(np.concatenate, zip(*Parallel(n_jobs=-1)(
					delayed(self._load_pred_gt)(gt_f, progress_bar if platform.system().lower() != 'windows' else None)
					for gt_f in gt_fs
					if (self.source/gt_f.relative_to(self.gt)).is_file()
				)))
			print("Computing threshold")
			if self.metric.lower() == 'f1':
				precision, recall, threshold = skmetrics.precision_recall_curve(gt, pred)
				f1s = 2 * precision * recall / (precision + recall)
				self.threshold = threshold[f1s.argmax()]
			elif self.metric.lower() == 'iou':
				threshold = np.unique(pred)
				if len(threshold) > 1000:
					threshold = np.linspace(0, 1, 1000)
				# Ensure enough RAM and CPU cores
				workers = max(16 * 2**30 // (16 * len(pred)), 12)
				if workers > 1:
					with tqdm_joblib(tqdm(desc="Computing IoUs", total=len(threshold))):
						ious = np.array(Parallel(n_jobs=-1)(
							delayed(skmetrics.jaccard_score)(gt, pred >= t)
							for t in threshold
						))
				else:
					ious = np.array([skmetrics.jaccard_score(gt, pred >= t) for t in tqdm(threshold, desc="Computing IoUs")])
				self.threshold = threshold[ious.argmax()]
			else:
				raise ValueError(f"Unknown metric {self.metric}")

		with tqdm(desc="Processing", total=len(source_fs)) as progress_bar, tqdm_joblib(progress_bar):  # leave=True causes a significant slowdown
			Parallel(n_jobs=-1)(
				delayed(self._process_image)(source_f, target_f)#, progress_bar if platform.system().lower() != 'windows' else None)
				for source_f, target_f in zip(source_fs, target_fs)
			)

	def _load_pred_gt(self, gt_f, progress_bar=None):
		if progress_bar:
			progress_bar.set_postfix(file=gt_f.name)

		gt_img = Image.open(gt_f).convert('1')
		pred_img = Image.open(self.source/gt_f.relative_to(self.gt)).convert('L')
		if self.resize:
			gt_img = gt_img.resize(self.resize)
			pred_img = pred_img.resize(self.resize)
		gt = np.array(gt_img).flatten()
		pred = np.array(pred_img).flatten() / 255
		return pred, gt

	def _process_image(self, source_f, target_f, progress_bar=None):
		if progress_bar:
			progress_bar.set_postfix(file=source_f.name)

		try:
			prob = np.array(Image.open(source_f).convert('L')) / 255
		except OSError as e:
			print(source_f)
			raise e
		bin = Image.fromarray(prob >= self.threshold).convert('1')
		bin.save(target_f)

	##############################
	# End of main code           #
	##############################

	# Make this class callable with arguments too without cluttering the __call__ method
	def run(self, *args, **kw):
		# Update with varargs
		kw.update(dict(zip(self._varargs, map(Path, args))))

		# Update with passed parameters
		for arg, value in list(kw.items()):
			if arg in self:
				self[arg] = value
				del kw[arg]
		self.extra.update(kw)

		return self()

	# Support for *-unpacking arguments
	def __iter__(self):
		return iter([self[attr] for attr in self._varargs])

	# Support for **-unpacking arguments
	def keys(self):
		return self.args().keys()

	#TEMPLATE: CLI arguments (don't need to touch this if you didn't add manual arguments)
	def process_command_line_options(self):
		ap = argparse.ArgumentParser(description="Copy files selectively to a new directory.")

		for attr, arg in self._automatic.items():
			if isinstance(arg, PathArg):
				arg.flags = attr
			else:
				name_flag = '--' + attr.replace("_", "-")
				if name_flag not in arg.flags:
					arg.flags = (name_flag, *arg.flags)
			arg.add_to_ap(ap)

		ap.add_argument('-r', '--resize', default=self.resize, nargs=2, metavar=("W", "H"), help="dimensions to resize images to")
		ap.add_argument('--gui', dest='_force_gui', action='store_true', help="force GUI (while keeping existing arguments)")
		ap.add_argument('-e', '--extra', default=self.extra, nargs='+', action=StoreDictPairsAction, help="any extra keyword-value argument pairs")
		ap.parse_args(namespace=self)

		if self._force_gui:
			return self.gui()
		return True

	def gui(self):
		gui = GUI(self)
		gui.mainloop()
		return gui.ok


class GUI(Tk):
	#TEMPLATE: GUI for arguments (don't need to touch this if you didn't add manual arguments)
	def __init__(self, argspace, *args, **kw):
		super().__init__(*args, **kw)
		self.args = argspace
		self.ok = False

		frame = Frame(self)
		frame.pack(fill=BOTH, expand=YES)

		self.auto_vars = {}
		path_frame = Frame(frame)
		path_frame.grid_columnconfigure(1, weight=1)
		path_row = 0
		chk_frame = Frame(frame)
		rad_frame = Frame(frame)
		rad_frame.grid_columnconfigure(1, weight=1)
		rad_row = 0
		sld_frame = Frame(frame)
		sld_frame.grid_columnconfigure(1, weight=1)
		sld_row = 0
		spin_frame = Frame(frame)
		spin_row = 0
		for attr, arg in self.args._automatic.items():
			if isinstance(arg, PathArg):
				self.auto_vars[attr] = PathVar(value=self.args[attr])
				lbl = Label(path_frame, text=f"{arg.name if arg.name else attr.title().replace('_', ' ')}:")
				lbl.grid(row=path_row, column=0, sticky='w')
				txt = Entry(path_frame, width=60, textvariable=self.auto_vars[attr])
				txt.grid(row=path_row, column=1)
				command = partial(self._browse_file, self.auto_vars[attr], arg.exts) if arg.exts else partial(self._browse_dir, self.auto_vars[attr])
				btn = Button(path_frame, text="Browse", command=command)
				btn.grid(row=path_row, column=2)
				ToolTip(lbl, arg.help)
				ToolTip(txt, arg.help)
				ToolTip(btn, arg.help)
				path_row += 1

			elif isinstance(arg, ChoiceArg):
				var_type = IntVar if arg.type is int else DoubleVar if arg.type is float else StringVar
				self.auto_vars[attr] = var_type(value=self.args[attr])
				text = arg.name if arg.name else arg.help if len(arg.help) <= 20 else attr.title().replace('_', ' ')
				text += ":"
				lbl = Label(rad_frame, text=text)
				lbl.grid(row=rad_row, column=0, sticky='w')
				current_frame = Frame(rad_frame)
				for choice in arg.choices:
					rad = Radiobutton(current_frame, text=str(choice), variable=self.auto_vars[attr], value=choice)
					rad.pack(side=LEFT)
				current_frame.grid(row=rad_row, column=1, sticky='w')
				rad_row += 1

			elif isinstance(arg, BoolArg):
				self.auto_vars[attr] = BooleanVar(value=self.args[attr])
				text = arg.name if arg.name else arg.help if len(arg.help) <= 80 else attr.title().replace('_', ' ')
				chk = Checkbutton(chk_frame, text=text, variable=self.auto_vars[attr], anchor='w')
				if text in {arg.name, attr.title().replace('_', ' ')}:
					ToolTip(chk, arg.help)
				chk.pack(fill=X, expand=YES)

			elif isinstance(arg, NumberArg):
				var_type = IntVar if arg.type is int else DoubleVar
				self.auto_vars[attr] = var_type(value=self.args[attr])
				text = f"{arg.name if arg.name else attr.title().replace('_', ' ')}:"
				if arg.gui_type.lower() == 'spinbox':
					lbl = Label(spin_frame, text=text)
					lbl.grid(row=spin_row, column=0, sticky='w')
					spin = Spinbox(spin_frame, from_=arg.min, to=arg.max, increment=arg.step, textvariable=self.auto_vars[attr])
					spin.grid(row=spin_row, column=1, sticky='w')
					spin_row += 1
				elif arg.gui_type.lower() in {'slider', 'scale'}:
					lbl = Label(sld_frame, text=text)
					lbl.grid(row=sld_row, column=0, sticky='w')
					sld = Scale(sld_frame, from_=arg.min, to=arg.max, resolution=arg.step, variable=self.auto_vars[attr], orient=HORIZONTAL)
					sld.grid(row=sld_row, column=1, sticky='we')
					sld_row += 1

			else:
				raise ValueError("Unknown argument type in automatic GUI construction")

		path_frame.pack(fill=X, expand=YES)
		rad_frame.pack(fill=X, expand=YES)
		chk_frame.pack(fill=X, expand=YES)
		sld_frame.pack(fill=X, expand=YES)
		spin_frame.pack(fill=X, expand=YES)

		#TEMPLATE: Add manual arguments here (can add them to the above auto frames as well)
		resize_frame = Frame(frame)
		resize_lbl = Label(resize_frame, text="Resize:")
		resize_lbl.pack(side=LEFT)
		self.resize_vars = [IntVar(value=x) for x in self.args.resize] if self.args.resize is not None else [IntVar(), IntVar()]
		resize_txts = [Entry(resize_frame, width=10, textvariable=var) for var in self.resize_vars]
		resize_txts[0].pack(side=LEFT)
		x_lbl = Label(resize_frame, text="x")
		x_lbl.pack(side=LEFT)
		resize_txts[1].pack(side=LEFT)
		resize_frame.pack(fill=X, expand=YES)

		self.extra_frame = ExtraFrame(frame)
		for key, value in self.args.extra.items():
			self.extra_frame.add_pair(key, str(value))
		self.extra_frame.pack(fill=X, expand=YES)

		ok_btn = Button(frame, text="OK", command=self.confirm)
		ok_btn.pack()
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

	#TEMPLATE: Setting arguments from GUI (don't need to touch this if you didn't add manual arguments)
	def confirm(self):
		for attr, var in self.auto_vars.items():
			self.args[attr] = var.get()

		self.args.resize = tuple(var.get() for var in self.resize_vars)
		if any(x == 0 for x in self.args.resize):
			self.args.resize = None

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

		self.key_txt = Entry(self, width=30)
		self.key_txt.insert(0, key)
		self.key_txt.grid(column=0, row=0, sticky='w')

		self.value_txt = Entry(self, width=30)
		self.value_txt.insert(0, value)
		self.value_txt.grid(column=1, row=0, sticky='w')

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


# Wrappers for automatic arguments
class _AutoArg:   # Can't use ABC because it breaks pickling
	def __init__(self, default, help, *flags, gui_name=None):
		self.default = default
		self.help = help
		self.flags = flags
		self.name = gui_name

	@abstractmethod
	def add_to_ap(self, ap):
		pass


class PathArg(_AutoArg):
	def __init__(self, default, help, *extensions, **kw):
		super().__init__(default, help, **kw)
		self.exts = extensions

	def add_to_ap(self, ap):
		ap.add_argument(self.flags, type=Path, nargs='?', default=self.default, help=self.help.lower())


class BoolArg(_AutoArg):
	def add_to_ap(self, ap):
		name = next((arg for arg in self.args if len(arg) > 2 and arg[:2] == '--'), self.args[0]).strip('-')
		help = self.help.lower()

		no_f = lambda arg: '--no-' + arg.strip('-') if len(arg) > 2 and arg[:2] == '--' else None
		str_to_bool = lambda s: s.lower() in {'true', 'yes', 't', 'y', '1'}

		group = ap.add_mutually_exclusive_group()
		group.add_argument(*self.flags, dest=name, nargs='?', default=self.default, const=True, type=str_to_bool, help=help)
		group.add_argument(*filter(None, map(no_f, self.flags)), dest=name, action='store_false', help="do not " + help)


class ChoiceArg(_AutoArg):
	def __init__(self, default, choices, help, *flags, type=None, **kw):
		super().__init__(default, help, *flags, **kw)
		self.choices = choices
		self.type = type

		if self.type is None:
			try:
				self.type = int if all(int(x) == x for x in self.choices) else float
			except ValueError:
				if all(isinstance(x, str) for x in self.choices):
					self.type = str

	def add_to_ap(self, ap):
		ap.add_argument(*self.flags, type=self.type, default=self.default, choices=self.choices, help=self.help.lower())


class NumberArg(_AutoArg):
	def __init__(self, default, range, help, *flags, type=None, gui_type='spinbox', **kw):
		super().__init__(default, help, *flags, **kw)
		self.type = None
		if self.type is None:
			self.type = int if all(int(x) == x for x in range) else float
		self.min, self.max = range[:2]
		self.step = range[2] if len(range) > 2 else 1 if self.type is int else .01
		self.range = self.min, self.max, self.step
		self.gui_type = gui_type

	def _type(self, x):
		x = self.type(x)
		if not self.min <= x <= self.max:
			raise ValueError(f"{self.flags[0]} {x} should be between {self.min} and {self.max}")
		return x

	def add_to_ap(self, ap):
		ap.add_argument(*self.flags, type=self._type, default=self.default, help=self.help.lower() + f" [{self.min} <= x <= {self.max}]")


if __name__ == '__main__':
	main = Main()

	# If CLI arguments, read them
	if len(sys.argv) > 1:
		if not main.process_command_line_options():
			# If CLI arguments weren't processed successfully, exit
			sys.exit(2)

	# Otherwise get them from a GUI
	else:
		if not main.gui():
			# If GUI was cancelled, exit
			sys.exit(1)

	main()

else:
	# Make module callable (python>=3.5)
	make_module_callable(__name__, Main().run)
