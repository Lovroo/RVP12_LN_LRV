#!/usr/bin/env python3

# Always import these
from abc import abstractmethod, ABC
import argparse
from ast import literal_eval
from functools import partial
from matej import pythonpath
from matej.callable import make_module_callable
from matej.collections import DotDict, ensure_iterable, is_iterable
from matej.gui.tkinter import ToolTip
from pathlib import Path
import sys
import textwrap
from tkinter import *
from tkinter.colorchooser import askcolor
from tkinter import filedialog

ROOT = Path(__file__).absolute().parent.parent
with pythonpath(ROOT):
	from eyez.utils import EYEZ
	if EYEZ is None:
		EYEZ = ROOT

# Import whatever else is needed
import importlib
from matej import logging as mlogging
import numpy as np
import re
import scipy.stats as sps
import shlex
import subprocess
from tqdm import tqdm


# f = /asdf/vsdaj/iosad.goi
# fname = iosad.goi
# bname = iosad
# ext = .goi
# dir = /asdf/vsdaj(/)
# mask = binary or multiclass segmentation mask
# prob = greyscale probabilistic intensity map
# annotation = mask overlayed on top of raw RGB image


#pylint: disable=attribute-defined-outside-init, access-member-before-definition


class Main(DotDict):
	def __init__(self):
		super().__init__()

		#TEMPLATE: Program description. Either a string or a tuple of two strings (one short, one longer)
		self._description = "Hypertune Model", "Script for hyperparameter tuning of a model"

		#TEMPLATE: Automatic arguments. These are added to the argument parser and GUI automatically.
		self._automatic = dict(
			# Path arguments
			# argument=PathArg(default value, help, *filetypes)
			# Default value can be None. In the GUI an empty path means a None path (not the current directory, as is the default in pathlib.Path)
			# Regarding filetypes: if directory, leave empty; if file but you don't want to give an extension list, use None; otherwise see https://stackoverflow.com/a/44403840/5769814
			train_script=PathArg(ROOT/'tools/train_torch_recognition_model.py', "Path to model training script. For automatic validation accuracy handling, it should print the best validation accuracy to stdout as 'Best validation accuracy: XX.XX%'"),
			log_file=PathArg(None, "File to log to (if not specified, will log to stdout)", '-l'),

			# String arguments
			conda_env=StrArg('torch', "Conda environment to use", '-e'),
			save_flag=StrArg('save-suffix', "Flag with which the string of comma-separated hyperparameter values will be sent to the training script. This can be useful for creating save subdirectories, for example", '-S', nullable=True),

			# Boolean arguments
			#TODO: Make this work with cmd parser (how do I pass argument values that start with a hyphen?)
			hyphenate=BoolArg(True, "Prefix hyphens to flags automatically when passing them to the script. Will prefix a single hyphen if the flag is one character and two hyphens otherwise. If the flag already starts with a hyphen, nothing will be prefixed.", "-H"),

			# Number arguments
			steps=NumberArg(50, (0, 100), "Number of hyperparameter setups to try. If 0, this will be determined automatically from the grid hyperparameters.", '-s'),

			# Choice arguments
			python=ChoiceArg('mamba', ('conda', 'mamba', 'python'), "Executable to use", '-r'),

			# Hyperparameter argument - works slightly differently (see associated classes)
			hyperparameters=HyperparamArg('-p', '--param'),
		)
		# Add all the above to argument list
		for attr, arg in self._automatic.items():
			self[attr] = arg.default

		#TEMPLATE: Other arguments. You'll have to manually add these to the argument parser and GUI.
		# self.complicated_argument = ["Default", "Value"]

		#TEMPLATE: Which arguments can be passed as varargs (paths are added by default)
		self._varargs = [attr for attr, arg in self._automatic.items() if isinstance(arg, PathArg)]
		# self._varargs.append(argument_name)

		#TEMPLATE: Other instance attributes you want to declare. These should start with _ so they don't get mixed up with the arguments.
		self._logger = None

		# Extra keyword arguments passed in with -E flag or in extra Key-Value frames in the GUI
		self.extra = DotDict()

	##############################
	# MAIN CODE                  #
	##############################

	def __call__(self):
		# Set up logging
		handlers = mlogging.console_handler_combo() if self.log_file is None else mlogging.tee_handler_combo(self.log_file)
		self._logger = mlogging.QueueLogger(__file__, *handlers)

		# Check paths
		if not self.train_script.is_file():
			raise ValueError(f"Training script {self.train_script} does not exist")

		# Check hyperparameters
		if self.hyperparameters is None:
			raise ValueError("No hyperparameters specified, why are you even running this script, dummy?")

		# Hyperparameter setup
		grid_parameters = [param for param in self.hyperparameters.values() if isinstance(param, GridHyperparameter)]
		other_parameters = [param for param in self.hyperparameters.values() if not isinstance(param, GridHyperparameter)]
		if not self.steps:
			self.steps = np.prod([len(p) for p in grid_parameters]) if grid_parameters else 1
		tqdm_steps = range(self.steps)
		if self.steps > 1 and self.log_file is not None:
			tqdm_steps = tqdm(tqdm_steps, desc="Hyperparameter tuning")
		best_hyperparameters = None, float('-inf')

		# Hyperparameter tuning
		for step in tqdm_steps:
			# Update hyperparameters
			for param in other_parameters:
				param.next()
			for param in grid_parameters[::-1]:
				try:
					param.next()
					break
				except StopIteration:
					pass

			# Log the hyperparameters
			hyperparameters = {name: param.value for name, param in self.hyperparameters.items()}
			rounded_hyperparameters = {}
			for name, value in hyperparameters.items():
				try:
					if 0 < abs(value) < 1e-3:
						rounded_hyperparameters[name] = np.format_float_scientific(value, 2, trim='-', exp_digits=1)
					else:
						rounded_hyperparameters[name] = np.format_float_positional(value, 3, trim='-', fractional=False)
				except TypeError:
					rounded_hyperparameters[name] = value
			if self.steps > 1:
				self._logger.info(f"Hyperparameter tuning step {step+1}/{self.steps} with hyperparameters: {hyperparameters}")
				if self.log_file is not None:
					tqdm_steps.set_postfix(rounded_hyperparameters)

			# Construct command
			cmd = [self.python, 'run', '--no-capture-output', '-n', self.conda_env] if self.python != 'python' else []
			cmd.extend(('python', '-u', str(self.train_script)))
			# Save directory
			if self.save_flag:
				cmd.extend(self._flagify(self.save_flag))
				cmd.append(', '.join(f'{shlex.split(name)[-1]}={value}' for name, value in rounded_hyperparameters.items()))
			# Hyperparameters
			for name, value in hyperparameters.items():
				cmd.extend(self._flagify(name))
				cmd.append(str(value))
			# Extra arguments
			for name, values in self.extra.items():
				cmd.extend(self._flagify(name))
				cmd.extend(map(str, values))

			# Run the command (we use Popen instead of run so we can print output in real time) #FIXME: tqdm makes this messy
			val_accuracy = 0
			with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8') as p:
				for line in p.stdout:
					line = line.strip()
					print(line)
					if 'best validation accuracy:' in line.lower():
						val_accuracy = re.search(r'\d+\.?\d*%?$', line).group()
						val_accuracy = float(val_accuracy[:-1]) if '%' in val_accuracy else 100 * float(val_accuracy)
			if p.returncode:
				raise subprocess.CalledProcessError(p.returncode, p.args)
			# p = subprocess.run(cmd, capture_output=True)

			# Evaluate the results
			if val_accuracy > best_hyperparameters[1]:
				best_hyperparameters = hyperparameters, val_accuracy

		# Log the best hyperparameters
		if self.steps > 1:
			self._logger.info(f"Best hyperparameters: {best_hyperparameters[0]} with validation accuracy: {best_hyperparameters[1]:.2f}%")

	def _flagify(self, name, hyphenate_all=False):
		result = shlex.split(name)
		if not self.hyphenate:
			return result
		for i in range(len(result) if hyphenate_all else 1):
			if not result[i].startswith('-'):
				result[i] = f'--{result[i]}' if len(result[i]) > 1 else f'-{result[i]}'
		return result

	##############################
	# END OF MAIN CODE           #
	##############################

	# Make this class callable with arguments too without cluttering the __call__ method
	def run(self, *args, **kw):
		# Update with varargs
		pathargs_count = sum(1 for arg in self._automatic.values() if isinstance(arg, PathArg))
		args = (Path(arg) if i < pathargs_count else arg for i, arg in enumerate(args))  # Assume the first varargs are the Paths
		kw.update(dict(zip(self._varargs, args)))

		# Update with passed parameters
		for arg, value in kw.items():
			if arg in self:
				self[arg] = value

		return self()

	def args(self):
		return {k: v for k, v in self.items() if not k.startswith('_')}

	def __str__(self):
		return str(self.args())

	# Support for *-unpacking arguments
	def __iter__(self):
		for attr in self._varargs:
			yield self[attr]

	# Support for **-unpacking arguments
	def keys(self):
		return self.args().keys()

	#TEMPLATE: CLI arguments (don't need to touch this if you didn't add manual arguments)
	def process_command_line_options(self):
		# Use long description (or the first one if there's only 1)
		ap = argparse.ArgumentParser(description=(ensure_iterable(self._description, str) * 2)[1], formatter_class=_CustomArgFormatter)

		for attr, arg in self._automatic.items():
			if not arg.flags:
				arg.flags = attr,
			else:
				name_flag = '--' + attr.replace("_", "-")
				if name_flag not in arg.flags:
					arg.flags = (name_flag, *arg.flags)
			arg.add_to_ap(ap)

		#TEMPLATE: Add your manual arguments here
		# ap.add_argument('-c', '--complicated-argument', nargs=2, help="this is a complicated argument")

		ap.add_argument('--gui', '--force-gui', dest='_force_gui', action='store_true', help="force GUI (while keeping existing arguments)")
		ap.add_argument('-E', '--extra', action=StoreExtraArg, help="any extra arguments that will be passed to the training script")
		ap.parse_args(namespace=self)

		if self._force_gui:
			return self.gui()
		return True

	def gui(self):
		gui = GUI(self)
		gui.mainloop()
		return gui.ok


def get_distribution(name):
	"""
	Get a distribution by name.

	Checks globals() first, then if the name contains a dot, tries to import module and get it from there, otherwise tries numpy first, then scipy.

	Parameters
	----------
	name : str
		Name of the distribution
	"""
	try:
		return globals()[name]
	except KeyError:
		if '.' in name:
			lib, f = name.rsplit('.', 1)
			lib = importlib.import_module(lib)
			return getattr(lib, f)
	try:
		return getattr(np.random.default_rng(), name)
	except AttributeError:
		return getattr(sps, name).rvs


def maybe(distribution='uniform', constant=0, prob=.5, *args):
	"""
	Return either a random value from the distribution or a constant value.

	Parameters
	----------
	distribution : str
		Name of the distribution to draw from
	constant : float
		Constant value to return
	prob : float
		Probability of returning the constant value (rather than drawing from the distribution)
	args : tuple
		Arguments to pass to the distribution
	"""
	if isinstance(distribution, str):
		distribution = get_distribution(distribution)
	return constant if np.random.default_rng().random() < prob else distribution(*args)


class GUI(Tk):
	#TEMPLATE: GUI for arguments (don't need to touch this if you didn't add manual arguments)
	def __init__(self, argspace, *args, **kw):
		super().__init__(*args, **kw)
		self.args = argspace
		self.ok = False

		self.title(ensure_iterable(self.args._description, str)[0])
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

		self.extra_frame = ExtraFrame(self.frame, title="Extra Training Script Arguments")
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
	def __init__(self, *args, title="", **kw):
		super().__init__(*args, **kw)
		self.pairs = []

		self.lbl = Label(self, text=title, width=60, anchor='w')
		self.key_lbl = Label(self, text="Key", width=30, anchor='w')
		self.value_lbl = Label(self, text="Value", width=30, anchor='w')

		self.add_btn = Button(self, text="+", command=self.add_pair)
		self.add_btn.grid()
		ToolTip(self.add_btn, "Add a new key-value pair")

	def add_pair(self, key="", value=""):
		pair_frame = KWFrame(self, pady=2, key=key, value=value)
		self.pairs.append(pair_frame)
		pair_frame.grid(row=len(self.pairs), columnspan=3, sticky='w')
		self.update_labels_and_button()

	def update_labels_and_button(self):
		self.lbl.grid(columnspan=2, row=0, sticky='w')
		if self.pairs:
			self.key_lbl.grid(column=0, row=1, sticky='w')
			self.value_lbl.grid(column=1, row=1, sticky='w')
		else:
			self.key_lbl.grid_remove()
			self.value_lbl.grid_remove()
		self.add_btn.grid(row=len(self.pairs) + 2)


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


class _NullableArg(_AutoArg):
	def __init__(self, default, help, *flags, nullable=None, null_phrases=('', 'none'), **kw):
		super().__init__(default, help, *flags, **kw)
		self.nullable = nullable
		self.null_phrases = null_phrases
		if default is None:
			if self.nullable is False:
				raise ValueError("Cannot have a None default value for a non-nullable argument")
			self.nullable = True
		self._type = (lambda s: None if s is None or s.lower() in self.null_phrases else self.type(s)) if self.nullable else self.type

	def __init_subclass__(cls, type_=str):
		super().__init_subclass__()
		cls.type = type_

	def add_to_ap(self, ap):
		ap.add_argument(*self.flags, type=self._type, nargs='?', default=self.default, help=self.help)


class StrArg(_NullableArg):
	pass


class PathArg(_NullableArg, type_=Path):
	pass


class BoolArg(_AutoArg):
	def add_to_ap(self, ap):
		name = next((arg for arg in self.flags if arg[:2] == '--'), self.flags[0]).strip('-')

		no_f = lambda arg: '--no-' + arg.strip('-') if arg[:2] == '--' else None
		str_to_bool = lambda s: s.lower() in {'true', 'yes', 't', 'y', '1'}

		group = ap.add_mutually_exclusive_group()
		group.add_argument(*self.flags, dest=name, nargs='?', default=self.default, const=not self.default, type=str_to_bool, help=self.help)
		group.add_argument(*filter(None, map(no_f, self.flags)), dest=name, action='store_false', help="Do not " + self.help[0].lower() + self.help[1:])


class ChoiceArg(_NullableArg):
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

		if self.nullable:
			self.choices = (*self.choices, None)
			if self.choice_descriptions:
				self.choice_descriptions = (*self.choice_descriptions, next((s for s in self.null_phrases if s).title(), "None"))

	def add_to_ap(self, ap):
		help = self.help.lower()
		if self.choice_descriptions:
			longest = max(len(str(choice)) for choice in self.choices)
			help += "\n" + "\n".join(f"\t{choice:>{longest}}: {description}" for choice, description in zip(self.choices, self.choice_descriptions)) + "\n"
		ap.add_argument(*self.flags, type=self._type, default=self.default, choices=self.choices, help=help)


#TODO: Extend the functionality of this class to allow tuples (so multiple sliders/spinboxes) and None in range (for no lower/upper limit or some default step value)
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


class Hyperparameter(ABC):
	def __init__(self, *args, **kw):
		self.value = None

	@abstractmethod
	def next(self):
		pass

	def __str__(self):
		return f"{type(self).__name__}({self.value})"

	__repr__ = __str__


class StaticHyperparameter(Hyperparameter):
	def __init__(self, value, *args, **kw):
		super().__init__(*args, **kw)
		self.value = value

	def next(self):
		return self.value


class RandomHyperparameter(Hyperparameter):
	def __init__(self, distribution=None, distribution_args=None, *args, **kw):
		super().__init__(*args, **kw)
		self.distribution = distribution or 'uniform'
		if isinstance(self.distribution, str):
			self.distribution = get_distribution(self.distribution)
		self.args = (0, 1) if distribution_args is None else tuple(distribution_args)

	def next(self):
		self.value = self.distribution(*self.args)
		return self.value

	def __str__(self):
		return f"{type(self).__name__}({self.distribution.__name__}{self.args if self.args else ''})"

	def __repr__(self):
		return f"{type(self).__name__}({self.distribution}{(', ' + str(self.args)) if self.args else ''})"


class GridHyperparameter(Hyperparameter):
	def __init__(self, values, *args, **kw):
		super().__init__(*args, **kw)
		self.values = values
		self.iter = iter(self.values)

	def next(self):
		try:
			self.value = next(self.iter)
		except StopIteration as e:
			self.iter = iter(self.values)
			self.value = next(self.iter)
			raise e
		return self.value

	def __str__(self):
		return f"{type(self).__name__}({self.values})"

	__repr__ = __str__

	def __len__(self):
		return len(self.values)


class HyperparamArg(_AutoArg):
	def __init__(self, *args, **kw):
		# No default value and help is defined in the StoreHyperparam action
		super().__init__(None, None, *args, **kw)

	def add_to_ap(self, ap):
		ap.add_argument(*self.flags, action=StoreHyperparam)


class StoreHyperparam(argparse.Action):
	def __init__(self, option_strings, dest, nargs=None, *args, help=None, metavar=None, **kw):
		super().__init__(
			option_strings,
			dest,
			nargs='+',
			*args,
			metavar="NAME VALUE [ARGS]",
			help="Hyperparameters to tune. If VALUE is a number, a static hyperparameter will be used. "
			     "If VALUE is a single list, a grid hyperparameter with those values will be used. "
				 "If VALUE is a single 1-, 2-, or 3-parameter tuple, a grid hyperparameter with values in that range will be used. "
				 "Otherwise, a random hyperparameter will be used. In this case, VALUE should be the name of the distribution and "
				 "any arguments passed to the distribution generation function can be passed as ARGS.",
			**kw
		)

	def __call__(self, parser, namespace, values, option_string=None):
		name, value, *args = values
		if namespace[self.dest] is None:
			namespace[self.dest] = {}
		namespace[self.dest][name] = self._hyperparam(value, *args)

	def _hyperparam(self, s, *args):
		try:
			value = literal_eval(s)
			if s[0] == '(' and s[-1] == ')':
				value = range(*ensure_iterable(value))
		except ValueError:
			return RandomHyperparameter(s, map(self._literal_eval, args))
		if is_iterable(value):
			return GridHyperparameter(value)
		return StaticHyperparameter(value)

	@staticmethod
	def _literal_eval(s):
		try:
			return literal_eval(s)
		except ValueError:
			return s


class StoreExtraArg(argparse.Action):
	def __init__(self, option_strings, dest, nargs=None, *args, metavar="KEY [VALUES ...]", **kw):
		super().__init__(option_strings, dest, nargs='+', *args, metavar=metavar, **kw)

	def __call__(self, parser, namespace, values, option_string=None):
		d = getattr(namespace, self.dest)
		if d is None:
			d = {}
			setattr(namespace, self.dest, d)
		key, *value = values
		d[key] = value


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
