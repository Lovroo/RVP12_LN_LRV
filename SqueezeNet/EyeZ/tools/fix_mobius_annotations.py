#!/usr/bin/env python3

# Always import these
from abc import abstractmethod
import argparse
from ast import literal_eval
from functools import partial
from matej.argparse import StoreDictPairsAction
from matej.callable import make_module_callable
from matej.collections import DotDict, ensure_iterable
from matej.gui.tkinter import ToolTip
from pathlib import Path
import sys
import textwrap
from tkinter import *
from tkinter.colorchooser import askcolor
import tkinter.filedialog as filedialog

# If you need EYEZ
ROOT = Path(__file__).absolute().parent.parent
if str(ROOT) not in sys.path:
	sys.path.append(str(ROOT))
from eyez.utils import EYEZ

# Import whatever else is needed
import cv2
from joblib.parallel import Parallel, delayed
from matej.parallel import tqdm_joblib
import numpy as np
import subprocess
from tqdm import tqdm


# f = /asdf/vsdaj/iosad.goi
# fname = iosad.goi
# bname = iosad
# ext = .goi
# dir = /asdf/vsdaj(/)


#pylint: disable=attribute-defined-outside-init


# Constants
IMG_EXTS = '.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff'


class Main(DotDict):
	def __init__(self):
		super().__init__()

		#TEMPLATE: Program description. Either a string or a tuple of two strings (one short, one longer)
		self._description = "Fix MOBIUS Annotations"

		#TEMPLATE: Automatic arguments. These are added to the argument parser and GUI automatically.
		self._automatic = dict(
			# Path arguments
			# argument=PathArg(default value, help, *filetypes)
			# Default value can be None. In the GUI an empty path means a None path (not the current directory, as is the default in pathlib.Path)
			# Regarding filetypes: if directory, leave empty; if file but you don't want to give an extension list, use None; otherwise see https://stackoverflow.com/a/44403840/5769814
			images=PathArg(EYEZ/'MOBIUS/Images', "Directory with raw RGB images"),
			annotations=PathArg(EYEZ/'MOBIUS/Other/Annotation Originals', "Directory with annotations"),
			save=PathArg(EYEZ/'MOBIUS/Annotations', "Directory to save fixed annotations to"),
			gimp=PathArg(r'C:\Program Files\GIMP\bin\gimp-console-2.10.exe', "Path to GIMP executable (only relevant with -f)"),
			script=PathArg(EYEZ/'MOBIUS/Other/Seminar/fix_projects.py', "Path to GIMP script (only relevant with -f)"),
			projects=PathArg(EYEZ/'MOBIUS/Other/Annotation Projects', "Directory with .xcf files (only relevant with -f)"),
			projects_save=PathArg(EYEZ/'MOBIUS/Other/Annotation Projects (New)', "Directory to save fixed .xcf files to (only relevant with -f)"),

			# Boolean arguments
			# argument=BoolArg(default value, help, *possible additional argument flags (--argument-name will be added automatically at the start if not present))
			# Note that this removes the ability to combine flags like -of (you have to use -o -f instead)
			overwrite=BoolArg(True, "Overwrite existing files in target", '-o'),
			fix_projects=BoolArg(True, "Fix project files first (this will overwrite the annotations folder)", '-f'),

			# Choice arguments
			# argument=ChoiceArg(default value, (choice1, choice2, ...), help, *argument flags, choice_descriptions=(), type=None)
			# If type not passed (or None), will try to infer (int -> float -> str)

			# Single number arguments
			# argument=NumberArg(default value, (min, max, step), help, *argument flags, type=None, gui_type='slider')
			# If type not passed (or None), will try to infer (int -> float). gui_type can be 'slider' or 'spinbox'

			# Colour arguments
			# argument=ColourArg(default value, help, *argument flags)
			sclera=ColourArg((255, 0, 0), "Colour of sclera channel", '-s'),
			iris=ColourArg((0, 255, 0), "Colour of iris channel", '-i'),
			pupil=ColourArg((0, 0, 255), "Colour of pupil channel", '-p')
		)
		# Add all the above to argument list
		for attr, arg in self._automatic.items():
			self[attr] = arg.default

		#TEMPLATE: Other arguments. You'll have to manually add these to the argument parser and GUI.
		# self.complicated_argument = ["Default", "Value"]

		#TEMPLATE: Which arguments can be passed as varargs (paths are added by default)
		self._varargs = [attr for attr, arg in self._automatic.items() if isinstance(arg, PathArg)]
		# self._varargs.append(argument_name)

		#TEMPLATE: Other instance attributes you want to declare (these should start with _ so they don't get mixed up with the arguments)
		# self._result = None

		# Extra keyword arguments passed in with -e flag or in extra Key-Value frames in the GUI
		self.extra = DotDict()

	def args(self):
		return {k: v for k, v in self.items() if not k.startswith('_')}

	def __str__(self):
		return str(self.args())

	# Support for *-unpacking arguments
	def __iter__(self):
		return iter([self[attr] for attr in self._varargs])

	# Support for **-unpacking arguments
	def keys(self):
		return self.args().keys()

	##############################
	# MAIN CODE                  #
	##############################

	def __call__(self):
		#TEMPLATE: Insert your own main code here. You can access the arguments as self.argname
		if not self.images.is_dir():
			raise ValueError(f"{self.images} is not a directory.")
		if not self.fix_projects and not self.annotations.is_dir():
			raise ValueError(f"{self.annotations} is not a directory.")

		# Invert colours since cv2 uses BGR instead of RGB
		self.sclera = self.sclera[::-1]
		self.iris = self.iris[::-1]
		self.pupil = self.pupil[::-1]

		# Find files
		image_fs = {f.stem: f for f in self.images.rglob('*') if f.suffix.lower() in IMG_EXTS}
		if self.fix_projects:
			annotation_fs = [self.annotations/f.relative_to(self.projects).with_suffix('.png') for f in self.projects.rglob('*.xcf') if f.stem in image_fs]
		else:
			annotation_fs = [f for f in self.annotations.rglob('*') if f.suffix.lower() in IMG_EXTS and f.stem in image_fs]
		target_fs = [self.save/f.relative_to(self.annotations) for f in annotation_fs]

		# If we're not overwriting, we need to filter out existing files
		# See https://stackoverflow.com/questions/17995302/filtering-two-lists-simultaneously
		if not self.overwrite:
			annotation_fs, target_fs = zip(*((annotation_f, target_f) for annotation_f, target_f in zip(annotation_fs, target_fs) if not target_f.is_file()))

		# Make necessary dirs so we don't run into 'path does not exist' errors
		for f in target_fs:
			f.parent.mkdir(parents=True, exist_ok=True)

		self._fix_projects()
		with tqdm_joblib(tqdm(list(zip(annotation_fs, target_fs)), desc="Fixing annotations")) as data:
			Parallel(n_jobs=-1)(
				delayed(self._fix_annotation)(image_fs[f.stem], f, target_f)#, data)
				for f, target_f in data
			)

	def _fix_projects(self):
		if not self.fix_projects:
			return
		if not self.projects.is_dir():
			raise ValueError(f"{self.projects} is not a directory.")

		# Code adapted from https://ntcore.com/?p=509 and
		# https://stackoverflow.com/questions/44430081/how-to-run-python-scripts-using-gimpfu-from-command-line
		pycode = f'import sys; sys.path.insert(0, "{self.script.parent}"); import {self.script.stem}; {self.script.stem}.run("{self.projects}", "{self.projects_save}", "{self.annotations}")'
		subprocess.run([self.gimp, '-idf', '--batch-interpreter', 'python-fu-eval', '-b', pycode, '-b', 'pdb.gimp_quit(1)'], check=True)

	def _fix_annotation(self, img_f, ann_f, target_f):
		# Code adapted from https://github.com/ozbej/Annotation-fixer/blob/master/fix_annotations.py

		# Parameters
		threshold = 16
		img = cv2.imread(str(img_f))
		ann = cv2.imread(str(ann_f))
		sclera_colour = np.array(self.sclera)
		iris_colour = np.array(self.iris)
		pupil_colour = np.array(self.pupil)

		# Find iris contours
		mask_iris = cv2.inRange(ann, np.clip(iris_colour - threshold, 0, None), np.clip(iris_colour + threshold, None, 255))
		contours_iris, _ = cv2.findContours(mask_iris, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
		biggest_contour_iris = max(contours_iris, key=cv2.contourArea)

		# Find sclera contours
		mask_sclera = cv2.inRange(ann, np.clip(sclera_colour - threshold, 0, None), np.clip(sclera_colour + threshold, None, 255))
		contours_sclera, _ = cv2.findContours(mask_sclera, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
		biggest_contour_sclera = max(contours_sclera, key=cv2.contourArea)
		# Create list of contours to fill inside
		contours_sclera_final = []
		if cv2.contourArea(biggest_contour_sclera) > 5000:
			contours_sclera_final.append(biggest_contour_sclera)
		# Get coordinates of the biggest sclera contour
		coordinates_sclera_biggest = self._get_contour_coordinates(biggest_contour_sclera)
		coordinates_sclera_biggest = sorted(coordinates_sclera_biggest, key=lambda tup: tup[1])
		top_sclera_biggest = coordinates_sclera_biggest[0]
		bottom_sclera_biggest = coordinates_sclera_biggest[-1]
		# Draw all sclera contours but the biggest one on the mask
		for c in contours_sclera:
			if not np.array_equal(biggest_contour_sclera, c):
				# Get coordinates of other contours
				coordinates_sclera = self._get_contour_coordinates(c)
				coordinates_sclera = sorted(coordinates_sclera, key=lambda tup: tup[1])
				top_sclera_other = coordinates_sclera[0]
				bottom_sclera_other = coordinates_sclera[-1]
				# Check that coordinates match
				if bottom_sclera_other[1] < top_sclera_biggest[1] or top_sclera_other[1] > bottom_sclera_biggest[1]:
					continue
				else:
					contours_sclera_final.append(c)

		# Find pupil contours
		mask_pupil = cv2.inRange(ann, np.clip(pupil_colour - threshold, 0, None), np.clip(pupil_colour + threshold, None, 255))
		contours_pupil, _ = cv2.findContours(mask_pupil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
		try:
			biggest_contour_pupil = max(contours_pupil, key=cv2.contourArea)
		except ValueError:
			print(ann_f)
			return

		# Fill missing edges
		iris_center = self._get_contour_center(biggest_contour_iris)
		hull_sclera = []
		for cnt in contours_sclera_final:
			hull_sclera.append(cv2.convexHull(cnt, False))
		cv2.drawContours(img, hull_sclera, -1, self.sclera, -1)
		if cv2.contourArea(biggest_contour_iris) > 2500 and (top_sclera_biggest[1] < iris_center[1] < bottom_sclera_biggest[1]):
			hull_iris = cv2.convexHull(biggest_contour_iris, False)
			cv2.drawContours(img, [hull_iris], -1, self.iris, -1)

		# Fill inside of final contours with correct color
		cv2.drawContours(img, contours_sclera_final, -1, self.sclera, -1)
		# if cv2.contourArea(biggest_contour_iris) > 2500 and (top_sclera_biggest[1] < iris_center[1] < bottom_sclera_biggest[1]):
		# 	cv2.drawContours(img, [biggest_contour_iris], -1, self.iris, -1)
		cv2.drawContours(img, [biggest_contour_iris], -1, self.iris, -1)
		pupil_center = self._get_contour_center(biggest_contour_pupil)
		# if cv2.contourArea(biggest_contour_pupil) > 2500 and (top_sclera_biggest[1] < pupil_center[1] < bottom_sclera_biggest[1]):
		# 	cv2.drawContours(img, [biggest_contour_pupil], -1, self.pupil, -1)
		cv2.drawContours(img, [biggest_contour_pupil], -1, self.pupil, -1)

		# Write to original image
		cv2.imwrite(str(target_f), img)

	@staticmethod
	def _get_contour_center(contour):
		m = cv2.moments(contour)
		cx = int(m["m10"] / m["m00"])
		cy = int(m["m01"] / m["m00"])
		return cx, cy

	@staticmethod
	def _get_contour_coordinates(contour):
		coordinates = list()
		approx_biggest = cv2.approxPolyDP(contour, 0.009 * cv2.arcLength(contour, True), True)
		n = approx_biggest.ravel()
		i = 0
		for j in n:
			if i % 2 == 0:
				x = n[i]
				y = n[i + 1]
				coordinates.append((x, y))
			i += 1
		return coordinates

	##############################
	# END OF MAIN CODE           #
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

	#TEMPLATE: CLI arguments (don't need to touch this if you didn't add manual arguments)
	def process_command_line_options(self):
		# Use long description (or the first one if there's only 1)
		ap = argparse.ArgumentParser(description=(ensure_iterable(self._description, str) * 2)[1], formatter_class=_CustomArgFormatter)

		for attr, arg in self._automatic.items():
			if isinstance(arg, PathArg):
				arg.flags = attr
			else:
				name_flag = '--' + attr.replace("_", "-")
				if name_flag not in arg.flags:
					arg.flags = (name_flag, *arg.flags)
			arg.add_to_ap(ap)

		#TEMPLATE: Add your manual arguments here
		# ap.add_argument('-c', '--complicated-argument', nargs=2, help="this is a complicated argument")

		ap.add_argument('--gui', '--force-gui', dest='_force_gui', action='store_true', help="force GUI (while keeping existing arguments)")
		ap.add_argument('-e', '--extra', nargs='+', metavar=("KEY VALUE"), action=StoreDictPairsAction, help="any extra keyword-value argument pairs")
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

		self.title(ensure_iterable(self.args._description, True)[0])
		self.frame = Frame(self)
		self.frame.pack(fill=BOTH, expand=YES)

		self.auto_vars = {}
		path_frame = Frame(self.frame)
		path_frame.grid_columnconfigure(1, weight=1)
		path_row = 0
		chk_frame = Frame(self.frame)
		rad_frame = Frame(self.frame)
		rad_frame.grid_columnconfigure(1, weight=1)
		rad_row = 0
		sld_frame = Frame(self.frame)
		sld_frame.grid_columnconfigure(1, weight=1)
		sld_row = 0
		spin_frame = Frame(self.frame)
		spin_row = 0
		clr_frame = Frame(self.frame)
		clr_row = 0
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
				lbl = Label(rad_frame, text=f"{arg.name if arg.name else arg.help if len(arg.help) <= 20 else attr.title().replace('_', ' ')}:")
				lbl.grid(row=rad_row, column=0, sticky='w')
				if not arg.name and len(arg.help) > 20:
					ToolTip(lbl, arg.help)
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
				if not arg.name and len(arg.help) > 80:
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
				ToolTip(lbl, arg.help)

			elif isinstance(arg, ColourArg):
				self.auto_vars[attr] = [IntVar(value=self.args[attr][i]) for i in range(3)]
				lbl = Label(clr_frame, text=f"{arg.name if arg.name else arg.help if len(arg.help) <= 20 else attr.title().replace('_', ' ')}:")
				lbl.grid(row=clr_row, column=0, sticky='w')
				if not arg.name and len(arg.help) > 20:
					ToolTip(lbl, arg.help)
				for channel, var, col in zip(("Red", "Green", "Blue"), self.auto_vars[attr], range(1, 4)):
					spin = Spinbox(clr_frame, from_=0, to=255, textvariable=var)
					spin.grid(row=clr_row, column=col, sticky='w')
					ToolTip(spin, channel)
				clr_btn = Button(clr_frame, text="◑", command=partial(self._pick_colour, self.auto_vars[attr]))
				clr_btn.grid(row=clr_row, column=4)
				ToolTip(clr_btn, "Colour Picker")
				clr_row += 1

			else:
				raise ValueError("Unknown argument type in automatic GUI construction")

		path_frame.pack(fill=X, expand=YES)
		rad_frame.pack(fill=X, expand=YES)
		chk_frame.pack(fill=X, expand=YES)
		sld_frame.pack(fill=X, expand=YES)
		spin_frame.pack(fill=X, expand=YES)
		clr_frame.pack(fill=X, expand=YES)

		#TEMPLATE: Add manual arguments here (can add them to the above auto frames as well)

		self.extra_frame = ExtraFrame(self.frame)
		for key, value in self.args.extra.items():
			self.extra_frame.add_pair(key, str(value))
		self.extra_frame.pack(fill=X, expand=YES)

		ok_btn = Button(self.frame, text="OK", command=self.confirm)
		ok_btn.pack()
		ok_btn.focus()

	def _browse_dir(self, target_var):
		init_dir = target_var.get()
		if init_dir:
			while not init_dir.is_dir():
				init_dir = init_dir.parent

		new_entry = filedialog.askdirectory(parent=self, initialdir=init_dir)
		if new_entry:
			target_var.set(new_entry)

	def _browse_file(self, target_var, exts=None):
		init_dir = target_var.get().parent
		if init_dir:
			while not init_dir.is_dir():
				init_dir = init_dir.parent

		if exts:
			new_entry = filedialog.askopenfilename(parent=self, filetypes=exts, initialdir=init_dir)
		else:
			new_entry = filedialog.askopenfilename(parent=self, initialdir=init_dir)

		if new_entry:
			target_var.set(new_entry)

	def _pick_colour(self, vars):
		colour = askcolor(parent=self.frame, initialcolor=tuple(var.get() for var in vars))[0]
		if colour:
			for var, c in zip(vars, colour):
				var.set(c)

	#TEMPLATE: Reading arguments from GUI (don't need to touch this if you didn't add manual arguments)
	def confirm(self):
		for attr, var in self.auto_vars.items():
			try:
				self.args[attr] = tuple(v.get() for v in var)
			except TypeError:
				self.args[attr] = var.get()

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
		super().__init__(*args, value=Path(value) if value is not None else None, **kw)

	def get(self):
		return Path(v) if (v := super().get()) else None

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


# Custom formatter that respects \n characters
class _CustomArgFormatter(argparse.RawTextHelpFormatter):
	def _split_lines(self, text, width):
		text = super()._split_lines(text, width)
		new_text = []

		# loop through all the lines to create the correct wrapping for each line segment.
		for line in text:
			if not line:
				# this would be a new line.
				new_text.append(line)
				continue

			# wrap the line's help segment which preserves new lines but ensures line lengths are honored
			new_text.extend(textwrap.wrap(line, width))

		return new_text

# Wrappers for automatic arguments
class _AutoArg:  # Can't use ABC because it breaks pickling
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
		name = next((arg for arg in self.flags if arg[:2] == '--'), self.flags[0]).strip('-')
		help = self.help.lower()

		no_f = lambda arg: '--no-' + arg.strip('-') if arg[:2] == '--' else None
		str_to_bool = lambda s: s.lower() in {'true', 'yes', 't', 'y', '1'}

		group = ap.add_mutually_exclusive_group()
		group.add_argument(*self.flags, dest=name, nargs='?', default=self.default, const=True, type=str_to_bool, help=help)
		group.add_argument(*filter(None, map(no_f, self.flags)), dest=name, action='store_false', help="do not " + help)


class ChoiceArg(_AutoArg):
	def __init__(self, default, choices, help, *flags, choice_descriptions=(), type=None, **kw):
		super().__init__(default, help, *flags, **kw)
		self.choices = choices
		self.choice_descriptions = choice_descriptions
		self.type = type

		if self.type is None:
			try:
				self.type = int if all(int(x) == x for x in self.choices) else float
			except ValueError:
				if all(isinstance(x, str) for x in self.choices):
					self.type = str

	def add_to_ap(self, ap):
		help = self.help.lower()
		if self.choice_descriptions:
			longest = max(len(str(choice)) for choice in self.choices)
			help += "\n" + "\n".join(f"\t{choice:>{longest}}: {description}" for choice, description in zip(self.choices, self.choice_descriptions)) + "\n"
		ap.add_argument(*self.flags, type=self.type, default=self.default, choices=self.choices, help=help)


#TODO: Extend the funcitonality of this class to allow tuples (so multiple sliders/spinboxes) and None in range (for no lower/upper limit or some default step value)
#      Spinboxes should be default gui_type for multiple values, slider for a single value. For a limited example, see IntTupleArg in overlay_masks.py
class NumberArg(_AutoArg):
	def __init__(self, default, range, help, *flags, type=None, gui_type='slider', **kw):
		super().__init__(default, help, *flags, **kw)
		self.type = type
		if self.type is None:
			self.type = int if all(int(x) == x for x in range) else float
		self.min, self.max = range[:2]
		self.step = range[2] if len(range) > 2 else 1 if self.type is int else .01
		self.range = self.min, self.max, self.step
		self.gui_type = gui_type

	def _type(self, x):
		x = self.type(x)
		if not self.min <= x <= self.max:
			raise argparse.ArgumentTypeError(f"{self.flags[0]} {x} should be between {self.min} and {self.max}")
		return x

	def add_to_ap(self, ap):
		ap.add_argument(*self.flags, type=self._type, default=self.default, help=self.help.lower() + f" [{self.min} <= x <= {self.max}]")


class ColourArg(_AutoArg):
	def _type(self, x):
		x = int(x)
		if not 0 <= x <= 255:
			raise argparse.ArgumentTypeError("Only 0-255 RGB values are supported in colour arguments")
		return x

	def add_to_ap(self, ap):
		ap.add_argument(*self.flags, type=self._type, nargs=3, metavar=("R", "G", "B"), default=self.default, help=self.help.lower())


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
