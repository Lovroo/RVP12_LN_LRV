#!/usr/bin/env python3

# Always import these
from abc import abstractmethod
import argparse
from functools import partial
from joblib.parallel import Parallel, delayed
from matej.argparse import StoreDictPairsAction
from matej.callable import make_module_callable
from matej.collections import DotDict, tmap
from matej.gui.tkinter import ToolTip
from matej.parallel import tqdm_joblib
from pathlib import Path
import sys
from tkinter import *
import tkinter.filedialog as filedialog
from numpy.lib.utils import source
from tqdm import tqdm

# If you need EYEZ
ROOT = Path(__file__).absolute().parent.parent
if str(ROOT) not in sys.path:
	sys.path.append(str(ROOT))
from eyez.utils import EYEZ

# Import whatever else is needed
from matej.string import multi_replace
import numpy as np
from PIL import Image
import re
from tkinter.colorchooser import askcolor


# f = /asdf/vsdaj/iosad.goi
# fname = iosad.goi
# bname = iosad
# ext = .goi
# dir = /asdf/vsdaj(/)


# Constants
IMG_EXTS = '.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff'
DEF_CHANNELS = {'sclera': (255, 0, 0), 'iris': (0, 255, 0), 'pupil': (0, 0, 255)}


class Main(DotDict):
	def __init__(self):
		#TEMPLATE: Automatic arguments. These are added to the argument parser and GUI automatically.
		self._automatic = dict(
			# Path arguments
			# argument=PathArg(default value, help, *filetypes)
			# Regarding filetypes: if directory, leave empty; if file but you don't want to give an extension list, use None; otherwise see https://stackoverflow.com/a/44403840/5769814
			source=PathArg(EYEZ/'Segmentation/SIP/Datasets/SBVPI/Annotations', "Directory with source files"),
			target=PathArg(EYEZ/'Segmentation/SIP/Datasets/SBVPI/Masks', "Directory to save to"),

			# Boolean arguments
			# argument=BoolArg(default value, help, *possible additional argument flags (--argument-name will be added automatically at the start if not present))
			# Note that this removes the ability to combine flags like -of (you have to use -o -f instead)
			flatten=BoolArg(False, "Flatten tree structure", '-f'),
			keep_colours=BoolArg(False, "Keep masks as colour with transparent BG instead of transforming them to white with black BG (Multiclass->Binary only)", '-k'),
			overwrite=BoolArg(True, "Overwrite existing files in target", '-o'),
			strict=BoolArg(False, "Only save masks when all listed channels are available (Binary->Multiclass only)", '-s'),

			# Choice arguments
			# argument=ChoiceArg(default value, (choice1, choice2, ...), help, *argument flags, choice_descriptions=(), type=None)
			# If type not passed (or None), will try to infer (int -> float -> str)
			mode=ChoiceArg('m2b', ('m2b', 'b2m'), "Multiclass -> Singleclass masks or vice versa", '-m', choice_descriptions=('Multiclass->Binary', 'Binary->Multiclass')),

			# Single number arguments
			# argument=NumberArg(default value, (min, max, step), help, *argument flags, type=None, gui_type='slider')
			# If type not passed (or None), will try to infer (int -> float). gui_type can be 'slider' or 'spinbox'
		)
		# Add all the above to argument list
		for attr, arg in self._automatic.items():
			self[attr] = arg.default

		self._varargs = [attr for attr, arg in self._automatic.items() if isinstance(arg, PathArg)]

		self.channels = DotDict()

	def __str__(self):
		return str(self.args())

	def args(self):
		return {k: v for k, v in self.items() if not k.startswith('_')}

	##############################
	# Main code                  #
	##############################

	def __call__(self):
		# Check for necessary existing directories
		if not self.source.is_dir():
			raise ValueError(f"{self.source} is not a directory.")

		# Filter out bad files
		source_fs = [f for f in self.source.rglob('*') if f.suffix.lower() in IMG_EXTS]
		if self.mode == 'b2m':
			source_fs = {f.with_stem(multi_replace(f.stem, {f'_{c}': '' for c in self.channels})) for f in source_fs}

		# Handle tree structure flattening
		target_dirs = [self.target if self.flatten else self.target/f.parent.relative_to(self.source) for f in source_fs]

		# Make necessary dirs so we don't run into 'path does not exist' errors
		for dir in target_dirs:
			dir.mkdir(parents=True, exist_ok=True)

		with tqdm_joblib(tqdm(list(zip(source_fs, target_dirs)), desc="Processing files")) as data:
			Parallel(n_jobs=-1)(
				delayed(self._process_file)(source_f, target_dir)#, data)
				for source_f, target_dir in data
			)

	def _process_file(self, source_f, target_dir, progress_bar=None):
		if progress_bar:
			progress_bar.set_postfix(file=source_f.stem)

		if self.mode == 'm2b':
			self._multi2bin(source_f, target_dir)
		elif self.mode == 'b2m':
			self._bin2multi(source_f, target_dir)
		else:
			raise ValueError(f"Unknown mode: {self.mode}")

	def _multi2bin(self, source_f, target_dir):
		mask = np.array(Image.open(source_f).convert('RGB'))
		for channel, colour in self.channels.items():
			target_f = target_dir/f'{source_f.stem}_{channel}.png'
			if not self.overwrite and target_f.is_file():
				continue
			if self.keep_colours:
				channel_mask = np.zeros((mask.shape[0], mask.shape[1], 4))
				channel_mask[np.isclose(mask, colour, atol=25, rtol=0).all(axis=-1)] = colour + (255,)
				Image.fromarray(np.uint8(channel_mask), 'RGBA').save(target_f)
			else:
				channel_mask = np.isclose(mask, colour, atol=25, rtol=0).all(axis=-1)
				Image.fromarray(np.uint8(channel_mask * 255), 'L').save(target_f)

	def _bin2multi(self, source_f, target_dir):
		target_f = target_dir/source_f.name
		if not self.overwrite and target_f.is_file():
			return
		mask = None
		for channel, colour in self.channels.items():
			try:
				channel_mask = np.squeeze(np.array(Image.open(source_f.with_stem(f'{source_f.stem}_{channel}')).convert('L')))
			except FileNotFoundError:
				if self.strict:
					return
				continue
			if mask is None:
				mask = np.zeros(channel_mask.shape + (3,), dtype=np.uint8)
			mask[np.isclose(channel_mask, 255, atol=25, rtol=0)] = colour
		Image.fromarray(mask, 'RGB').save(target_f)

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

		ap.add_argument('--gui', dest='_force_gui', action='store_true', help="force GUI (while keeping existing arguments)")
		ap.add_argument('-c', '--channel', dest='channels', action=StoreDictPairsAction, nargs='+', help="channel-colour mapping pair (specified as 'channel r,g,b')")
		ap.parse_args(namespace=self)

		if not self.channels:
			self.channels = DEF_CHANNELS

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

		self.channel_frame = ChannelFrame(frame)
		if not self.args.channels:
			self.args.channels = DEF_CHANNELS
		for channel, colour in self.args.channels.items():
			self.channel_frame.add_pair(channel, colour)
		self.channel_frame.pack(fill=X, expand=YES)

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

	#TEMPLATE: Reading arguments from GUI (don't need to touch this if you didn't add manual arguments)
	def confirm(self):
		for attr, var in self.auto_vars.items():
			self.args[attr] = var.get()

		self.args.channels.clear()
		for cc in self.channel_frame.pairs:
			if cc.channel and cc.colour:
				self.args.channels[cc.channel] = cc.colour

		self.ok = True
		self.destroy()


class PathVar(Variable):
	def __init__(self, *args, value=None, **kw):
		super().__init__(*args, value=Path(value), **kw)

	def get(self):
		return Path(super().get())

	def set(self, value):
		return super().set(Path(value))


class ChannelFrame(Frame):
	def __init__(self, *args, **kw):
		super().__init__(*args, **kw)
		self.pairs = []

		self.key_lbl = Label(self, width=30, text="Channel", anchor='w')
		self.value_lbl = Label(self, width=30, text="Colour", anchor='w')

		self.add_btn = Button(self, text="+", command=self.add_pair)
		self.add_btn.grid()
		ToolTip(self.add_btn, "Add a new key-value pair")

	def add_pair(self, key="", value=""):
		pair_frame = CCFrame(self, pady=2, key=key, value=value)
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


class CCFrame(Frame):
	def __init__(self, *args, key="", value="", **kw):
		super().__init__(*args, **kw)

		self.key_txt = Entry(self, width=30)
		self.key_txt.insert(0, key)
		self.key_txt.grid(column=0, row=0, sticky='w')

		self.value_txt = Entry(self, width=30)
		self.value_txt.insert(0, value)
		self.value_txt.grid(column=1, row=0, sticky='w')

		self.colour_btn = Button(self, text="Colour", command=self.pick_colour)
		self.colour_btn.grid(column=2, row=0)

		remove_btn = Button(self, text="-", command=self.remove)
		remove_btn.grid(column=3, row=0)
		ToolTip(remove_btn, "Remove this key-value pair")

	def pick_colour(self):
		init_colour = self.colour if self.colour else (0, 255, 0)
		colour = askcolor(parent=self.colour_btn, initialcolor=init_colour)[0]
		if colour:
			self.value_txt.delete(0, END)
			self.value_txt.insert(0, " ".join(map(str, map(int, colour))))

	@property
	def channel(self):
		return self.key_txt.get()

	@property
	def colour(self):
		try:
			return tmap(int, re.split(r'[ ,;:-]', self.value_txt.get().strip().strip(r'()[]{}')))
		except (TypeError, ValueError):
			return None

	def remove(self):
		i = self.master.pairs.index(self)
		del self.master.pairs[i]
		for pair in self.master.pairs[i:]:
			pair.grid(row=pair.grid_info()['row'] - 1)
		self.master.update_labels_and_button()
		self.destroy()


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
		name = next((arg for arg in self.flags if len(arg) > 2 and arg[:2] == '--'), self.flags[0]).strip('-')
		help = self.help.lower()

		no_f = lambda arg: '--no-' + arg.strip('-') if len(arg) > 2 and arg[:2] == '--' else None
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
