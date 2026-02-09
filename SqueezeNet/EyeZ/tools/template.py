#!/usr/bin/env python3

# Always import these
from abc import abstractmethod
from ast import literal_eval
from functools import partial
from matej import pythonpath
import matej.argparse as marg
from matej.callable import make_module_callable
from matej.collections import DotDict, ensure_iterable, smap, tmap
from matej.gui.tkinter import ToolTip
import operator as op
from pathlib import Path
import sys
from tkinter import *
from tkinter.colorchooser import askcolor
from tkinter import filedialog
import warnings

# If you need EYEZ
#TODO: Make this importing only happen once EYEZ is actually used in code
ROOT = Path(__file__).absolute().parent.parent
with pythonpath(ROOT):
	from eyez.utils import EYEZ

# Import whatever else is needed
from joblib.parallel import Parallel, delayed
from matej.parallel import tqdm_joblib
import numpy as np
from PIL import Image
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


# Constants
IMG_EXTS = '.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff'


class Main(DotDict):
	def __init__(self):
		super().__init__()

		#TEMPLATE: Program description. Either a string or a tuple of two strings (one short, one longer).
		self._description = "Template", "Template for scripts that can be run via CLI arguments or through the GUI"

		#TEMPLATE: Automatic arguments. These are added to the argument parser and GUI automatically.
		self._automatic = dict(
			# Path arguments
			# argument=PathArg(default value, help, *filetypes)
			# Default value can be None. In the GUI an empty path means a None path (not the current directory, as is the default in pathlib.Path)
			# Regarding filetypes: if directory, leave empty; if file but you don't want to give an extension list, use None; otherwise see https://stackoverflow.com/a/44403840/5769814
			source=PathArg(EYEZ/'MOBIUS/Images', "Directory with source files"),
			target=PathArg(EYEZ/'MOBIUS/Masks', "Directory to save to"),

			# String argumnets
			# argument=StrArg(default value, help, *possible additional argument flags)
			model_name=StrArg("ScleraNET", "Name of the model", '-n'),

			# Boolean arguments
			# argument=BoolArg(default value, help, *argument flags)
			# Passing any of the *flags with a value (e.g. -o True) will set the argument to that value
			# Passing any of the *flags without a value (e.g. -o) will toggle (flip) the default argument value
			# Passing --argument-name and --no-argument-name (e.g. --no-overwrite), which are added automatically, will always set the argument to True and False, respectively
			# Note that with these arguments you cannot combine flags like -of (you have to use -o -f instead)
			overwrite=BoolArg(True, "Overwrite existing files in target", '-o'),

			# Choice arguments
			# argument=ChoiceArg(default value, (choice1, choice2, ...), help, *argument flags, choice_descriptions=(), type=None)
			# If type not passed (or None), will try to infer (int -> float -> str)
			dataset=ChoiceArg('MOBIUS', ('MOBIUS', 'SBVPI', 'None'), "Dataset type (for naming pattern)", '-d'),
			mode=ChoiceArg('t2b', ('t2b', 'b2t', 's'), "Mode of operation", '-m', choice_descriptions=("Top-to-Bottom", "Bottom-to-Top", "Side-to-Side")),

			# Single number arguments
			# argument=NumberArg(default value, (min, max, step), help, *argument flags, type=None, gui_type='slider')
			# If type not passed (or None), will try to infer (int -> float). gui_type can be 'slider' or 'spinbox'
			scale=NumberArg(1, (0, 1, .1), "Scale factor for the input images", '-s'),
			size=NumberArg((256, 256), (0, None, 2), "Size of the input images", '-S'),

			# Colour arguments
			# argument=ColourArg(default value, help, *argument flags)
			colour=ColourArg((255, 0, 0), "Colour of the sclera channel", '-c'),
		)
		# Add all the above to argument list
		for attr, arg in self._automatic.items():
			self[attr] = arg.default

		#TEMPLATE: Other arguments. You'll have to manually add these to the argument parser and GUI.
		# self.complicated_argument = ["Default", "Value"]

		#TEMPLATE: Which arguments are positional and can be passed as varargs (paths are added by default)
		self._positional = [attr for attr, arg in self._automatic.items() if isinstance(arg, PathArg)]
		# self._positional.append(argument_name)

		#TEMPLATE: Other instance attributes you want to declare (these should start with _ so they don't get mixed up with the arguments)
		# self._result = None

		# Extra keyword arguments passed in with -E flag or in extra Key-Value frames in the GUI
		self.extra = DotDict()

	##############################
	# MAIN CODE                  #
	##############################

	def __call__(self):
		#TEMPLATE: Insert your own main code here. You can access the arguments as self.argname
		print(self)

	##############################
	# END OF MAIN CODE           #
	##############################

	# Make this class callable with arguments too without cluttering the __call__ method
	@classmethod
	def run(cls, *args, **kw):
		self = cls()

		# Update with varargs
		pathargs_count = sum(1 for arg in self._automatic.values() if isinstance(arg, PathArg))
		args = (Path(arg) if i < pathargs_count else arg for i, arg in enumerate(args))  # Assume the first varargs are the Paths
		kw.update(dict(zip(self._positional, args)))

		# Update with passed parameters
		for arg, value in list(kw.items()):
			if arg in self:
				self[arg] = value
				del kw[arg]
		self.extra.update(kw)

		return self()

	def args(self):
		return {k: v for k, v in self.items() if not k.startswith('_')}

	def __str__(self):
		return str(self.args())

	# Support for *-unpacking arguments
	def __iter__(self):
		for attr in self._positional:
			yield self[attr]

	# Support for **-unpacking arguments
	def keys(self):
		return self.args().keys()

	#TEMPLATE: CLI arguments (don't need to touch this if you didn't add manual arguments)
	def process_command_line_options(self):
		# Use long description (or the first one if there's only 1)
		ap = marg.ArgParser(description=(ensure_iterable(self._description, str) * 2)[1])

		for attr, arg in self._automatic.items():
			if arg in self._positional:
				arg.flags = [attr]
			else:
				name_flag = '--' + attr.replace("_", "-")
				if name_flag not in arg.flags:
					arg.flags = (name_flag, *arg.flags)
			arg.add_to_ap(ap)

		#TEMPLATE: Add your manual arguments here
		# ap.add_argument('-c', '--complicated-argument', nargs=2, help="this is a complicated argument")

		ap.add_argument('--gui', '--force-gui', dest='_force_gui', action='store_true', help="force GUI (while keeping existing arguments)")
		ap.add_argument('-E', '--extra', action=marg.StoreDictPairsAction, help="any extra keyword-value argument pairs")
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

		self.title(ensure_iterable(self.args._description, str)[0])
		self.frame = Frame(self)
		self.frame.pack(fill=BOTH, expand=YES)

		self.auto_vars = {}
		for arg_type in smap(type, self.args._automatic.values()):
			arg_type.init_gui(self)
		for attr, arg in self.args._automatic.items():
			self.auto_vars[attr] = arg.add_to_gui(self, attr)

		#TEMPLATE: Add manual arguments here (can add them to the frames generated by the autoargs above as well)

		self.extra_frame = ExtraFrame(self.frame, title="Extra Arguments")
		for key, value in self.args.extra.items():
			self.extra_frame.add_pair(key, str(value))
		self.extra_frame.pack(fill=X, expand=YES)

		ok_btn = Button(self.frame, text="OK", command=self.confirm)
		ok_btn.pack()
		ok_btn.focus()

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


# Wrappers for automatic arguments
class _GUIArg:  # Can't use ABC because it breaks pickling
	def __init__(self, default, help, gui_name=None):
		self.default = default
		self.gui_text = help
		self.name = gui_name

	@staticmethod
	@abstractmethod
	def init_gui(gui):
		""" Called once when the GUI is first created. Initialise any GUI stuff such as frame, row, etc. here. """

	@abstractmethod
	def add_to_gui(self, gui, attr):
		"""
		Add the argument to the GUI.

		Parameters
		----------
		gui : GUI
			The GUI object.
		attr : str
			The name of the attribute.

		Returns
		-------
		var : Union[Variable, Collection[Variable]]
			The :class:`Variable` object (or a collection thereof), which contains the value of this argument.
		"""


class PathVar(Variable):
	def __init__(self, *args, value=None, **kw):
		super().__init__(*args, value=Path(value) if value is not None else None, **kw)

	def get(self):
		return Path(v) if (v := super().get()) else None

	def set(self, value):
		return super().set(Path(value))


#TODO: Honestly, I should cool it with positional arguments, they're a mess when there's more than 1 or 2. Just make everything flag args instead.
#TODO: Ideally, in my ArgParser class definition I should allow some flag arguments to be passed positionally (add 'positional' parameter to Arg definition), but that's quite complicated.
class PathArg(marg.PathArg, _GUIArg):
	def __init__(self, default, help, *extensions, **kw):
		super().__init__(default=default, help=help, **kw)
		self.exts = extensions

	@staticmethod
	def init_gui(gui):
		gui.path_frame = Frame(gui.frame)
		gui.path_frame.grid_columnconfigure(1, weight=1)
		gui.path_frame.pack(fill=X, expand=YES)
		gui.path_row = 0

	def add_to_gui(self, gui, attr):
		var = PathVar(value=gui.args[attr])
		lbl = Label(gui.path_frame, text=f"{self.name if self.name else attr.title().replace('_', ' ')}:")
		lbl.grid(row=gui.path_row, column=0, sticky='w')
		txt = Entry(gui.path_frame, width=60, textvariable=var)
		txt.grid(row=gui.path_row, column=1)
		command = partial(self._browse_file, gui, var, self.exts) if self.exts else partial(self._browse_dir, gui, var)
		btn = Button(gui.path_frame, text="Browse", command=command)
		btn.grid(row=gui.path_row, column=2)
		ToolTip(lbl, self.gui_text)
		ToolTip(txt, self.gui_text)
		ToolTip(btn, self.gui_text)
		gui.path_row += 1
		return var

	@staticmethod
	def _browse_dir(parent, target_var):
		init_dir = target_var.get()
		if init_dir:
			while not init_dir.is_dir():
				init_dir = init_dir.parent
		new_entry = filedialog.askdirectory(parent=parent, initialdir=init_dir)
		if new_entry:
			target_var.set(new_entry)

	@staticmethod
	def _browse_file(parent, target_var, exts=None):
		init_dir = target_var.get().parent
		if init_dir:
			while not init_dir.is_dir():
				init_dir = init_dir.parent
		if exts:
			new_entry = filedialog.askopenfilename(parent=parent, filetypes=exts, initialdir=init_dir)
		else:
			new_entry = filedialog.askopenfilename(parent=parent, initialdir=init_dir)
		if new_entry:
			target_var.set(new_entry)


class StrArg(marg.StrArg, _GUIArg):
	@staticmethod
	def init_gui(gui):
		gui.str_frame = Frame(gui.frame)
		gui.str_frame.grid_columnconfigure(1, weight=1)
		gui.str_frame.pack(fill=X, expand=YES)
		gui.str_row = 0

	def add_to_gui(self, gui, attr):
		var = StringVar(value=gui.args[attr])
		lbl = Label(gui.str_frame, text=f"{self.name if self.name else attr.title().replace('_', ' ')}:")
		lbl.grid(row=gui.str_row, column=0, sticky='w')
		txt = Entry(gui.str_frame, width=60, textvariable=var)
		txt.grid(row=gui.str_row, column=1)
		ToolTip(lbl, self.gui_text)
		ToolTip(txt, self.gui_text)
		gui.str_row += 1
		return var


class BoolArg(marg.BoolArg, _GUIArg):
	@staticmethod
	def init_gui(gui):
		gui.chk_frame = Frame(gui.frame)
		gui.chk_frame.pack(fill=X, expand=YES)

	def add_to_gui(self, gui, attr):
		var = BooleanVar(value=gui.args[attr])
		text = self.name if self.name else self.gui_text if len(self.gui_text) <= 80 else attr.title().replace('_', ' ')
		chk = Checkbutton(gui.chk_frame, text=text, variable=var, anchor='w')
		if not self.name and len(self.gui_text) > 80:
			ToolTip(chk, self.gui_text)
		chk.pack(fill=X, expand=YES)
		return var


#TODO: Choice args should also allow dropdown menus (for long lists)
class ChoiceArg(marg.ChoiceArg, _GUIArg):
	@staticmethod
	def init_gui(gui):
		gui.rad_frame = Frame(gui.self.frame)
		gui.rad_frame.grid_columnconfigure(1, weight=1)
		gui.rad_frame.pack(fill=X, expand=YES)
		gui.rad_row = 0

	def add_to_gui(self, gui, attr):
		var_type = IntVar if self.type is int else DoubleVar if self.type is float else StringVar
		var = var_type(value=gui.args[attr])
		lbl = Label(gui.rad_frame, text=f"{self.name if self.name else self.gui_text if len(self.gui_text) <= 20 else attr.title().replace('_', ' ')}:")
		lbl.grid(row=gui.rad_row, column=0, sticky='w')
		if not self.name and len(self.gui_text) > 20:
			ToolTip(lbl, self.gui_text)
		current_frame = Frame(gui.rad_frame)
		short_descriptions = self.choice_descriptions if self.choice_descriptions and all(len(desc) <= 20 for desc in self.choice_descriptions) else map(str, self.choices)
		for choice, short_description, full_description in zip(self.choices, short_descriptions, self.choice_descriptions):
			rad = Radiobutton(current_frame, text=short_description, variable=var, value=choice)
			if short_description != full_description:
				ToolTip(rad, full_description)
			rad.pack(side=LEFT)
		current_frame.grid(row=gui.rad_row, column=1, sticky='w')
		gui.rad_row += 1
		return var


class NumberArg(marg.NumberArg, _GUIArg):
	def __init__(self, default, range, help, *args, nargs=1, gui_type=None, **kw):
		super().__init__(default=default, help=help, *args, nargs=nargs, range=range[:2], **kw)
		self.min, self.max = range[:2]
		self.step = range[2] if len(range) > 2 else 1 if self.type is int else (self.max - self.min) / 100 if self.max is not None and self.min is not None else .01
		self.range = self.min, self.max, self.step
		self.nargs = nargs
		self.gui_type = gui_type
		if self.gui_type is None:
			self.gui_type = 'slider' if (self.nargs == 1 or isinstance(self.nargs, str)) and self.min is not None and self.max is not None else 'spinbox'

	@staticmethod
	def init_gui(gui):
		gui.sld_frame = Frame(gui.frame)
		gui.sld_frame.grid_columnconfigure(1, weight=1)
		gui.spin_frame = Frame(gui.frame)
		gui.sld_frame.pack(fill=X, expand=YES)
		gui.spin_frame.pack(fill=X, expand=YES)
		gui.sld_row = 0
		gui.spin_row = 0

	def add_to_gui(self, gui, attr):
		if not isinstance(self.nargs, int):
			warnings.warn("The GUI does not know how to handle variable length arguments, use integer nargs or use the CLI instead")
			self.nargs = 1
		var_type = IntVar if self.type is int else DoubleVar
		vars = [var_type(value=gui.args[attr][i]) for i in range(self.nargs)]
		text = f"{self.name if self.name else attr.title().replace('_', ' ')}:"
		if self.gui_type.lower() == 'spinbox':
			lbl = Label(gui.spin_frame, text=text)
			lbl.grid(row=gui.spin_row, column=0, sticky='w')
			for var in vars:
				spin = Spinbox(gui.spin_frame, from_=self.min, to=self.max, increment=self.step, textvariable=var)
			spin.grid(row=gui.spin_row, column=1, sticky='w')
			gui.spin_row += 1
		elif self.gui_type.lower() in {'slider', 'scale'}:
			lbl = Label(gui.sld_frame, text=text)
			lbl.grid(row=gui.sld_row, column=0, sticky='w')
			for var in vars:
				sld = Scale(gui.sld_frame, from_=self.min, to=self.max, resolution=self.step, variable=var, orient=HORIZONTAL)
			sld.grid(row=gui.sld_row, column=1, sticky='we')
			gui.sld_row += 1
		ToolTip(lbl, self.gui_text)


class ColourArg(NumberArg):
	"""
	Colour argument.

	This class also adds the ability to pick a colour using a colourwheel popup, however this functionality
	currently only supports RGB colours in the integer range 0-255.
	"""

	def __init__(self, *args, channels=("Red", "Green", "Blue"), **kw):
		"""
		Initialise the colour argument.

		Parameters
		----------
		channels : Union[str, Collection[str]], default=("Red", "Green", "Blue")
			The name(s) of the colour channels.
		"""
		channels = ensure_iterable(channels, True)
		kw.setdefault('range', (0, 255, 1))
		kw.setdefault('nargs', len(channels))
		kw.setdefault('metavar', tmap(op.itemgetter(0), channels))
		kw.setdefault('gui_type', 'spinbox')
		super().__init__(*args, **kw)
		self.channels = channels

	@staticmethod
	def init_gui(gui):
		gui.clr_frame = Frame(gui.frame)
		gui.clr_frame.pack(fill=X, expand=YES)
		gui.clr_row = 0

	def add_to_gui(self, gui, attr):
		var_type = IntVar if self.type is int else DoubleVar
		vars = [var_type(value=gui.args[attr][i]) for i in range(self.kw['nargs'])]
		lbl = Label(gui.clr_frame, text=f"{self.name if self.name else self.gui_text if len(self.gui_text) <= 20 else attr.title().replace('_', ' ')}:")
		lbl.grid(row=gui.clr_row, column=0, sticky='w')
		if not self.name and len(self.gui_text) > 20:
			ToolTip(lbl, self.gui_text)
		for channel, var, col in zip(self.channels, vars, range(1, self.kw['nargs'] + 1)):
			spin = Spinbox(gui.clr_frame, from_=self.min, to=self.max, textvariable=var)
			spin.grid(row=gui.clr_row, column=col, sticky='w')
			ToolTip(spin, channel)
		clr_btn = Button(gui.clr_frame, text="◑", command=partial(self._pick_colour, gui, vars))
		clr_btn.grid(row=gui.clr_row, column=self.kw['nargs'] + 1)
		ToolTip(clr_btn, "Colour Picker")
		gui.clr_row += 1
		return vars

	@staticmethod
	def _pick_colour(parent, vars):
		colour = askcolor(parent=parent, initialcolor=tuple(var.get() for var in vars))[0]
		if colour:
			for var, c in zip(vars, colour):
				var.set(c)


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
	make_module_callable(__name__, Main.run)
