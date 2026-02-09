#!/usr/bin/env python3

# Always import these
import argparse
from ast import literal_eval
from functools import partial
from joblib.parallel import Parallel, delayed
from matej.argparse import StoreDictPairsAction
from matej.callable import make_module_callable
from matej.collections import DotDict, ensure_iterable, lmap, smap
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
import matplotlib.pyplot as plt
#import matplotlib.ticker as tick
import numpy as np
import operator as op
#from scipy import stats


# Constants
IMG_EXTS = '.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff'
CMAP = plt.cm.plasma


class Main(DotDict):
	def __init__(self):
		#TEMPLATE: Path arguments. These are added to the argument parser and GUI automatically.
		# argument=(default value, help, *filetypes)
		# Regarding filetypes: if directory, leave empty; if file but you don't want to give an extension list, use None; otherwise see https://stackoverflow.com/a/44403840/5769814
		self._paths = dict(
			dataset=(EYEZ/'MOBIUS/Images', "Dataset root directory)"),
			info=(EYEZ/'MOBIUS/data.csv', "File with subject information", ("Comma-separated values", '.csv'), ("Text files", '.txt'), ("Excel files", '.xlsx .xls')),
			save=(EYEZ/'MOBIUS/Other/Figures', "Directory to save plots to (if passed in empty, will show plots without saving)")
		)
		#TEMPLATE: Boolean arguments. These are added to the argument parser and GUI automatically.
		# argument=(default value, help, *possible additional argument flags (--argument-name will be added automatically at the end if not present))
		# Note that this removes the ability to combine flags like -of (you have to use -o -f instead)
		self._bools = dict(
			check_masks=(True, "Only count images/subjects that have corresponding sclera masks", '-m', '--masks', '--check-masks'),
			overwrite=(True, "Overwrite existing file", '-o', '--overwrite')
		)
		#TEMPLATE: Choice arguments. These are added to the argument parser and GUI automatically.
		# argument=(default value, (choice1, choice2, ...), type, help, *possible additional argument flags)
		self._choices = dict(
			dataset_type=('MOBIUS', ('MOBIUS', 'SBVPI'), str, "Dataset (required for naming convention and to know what attributes to plot)", '-d', '--dataset'),
			y_data=('# Images', ('# Images', '# Subjects'), str, "Plot y-axis data (if # Subjects is chosen, only subject info will be plotted)", '-y', '--y-data')
		)

		# Add all the above to argument list
		for attr, (value, *_) in {**self._paths, **self._bools, **self._choices}.items():
			self[attr] = value

		#TEMPLATE: Other arguments. You'll have to manually add these to the argument parser and GUI.
		# self.argname = default value

		# Extra keyword arguments
		self.extra = DotDict()

	def __str__(self):
		return str(self.args())

	def args(self):
		return {k: v for k, v in self.items() if not k.startswith('_')}

	def __call__(self):
		#TEMPLATE: This is the main code
		if self.dataset_type == 'MOBIUS':
			plot = self._plot_mobius
		elif self.dataset_type == 'SBVPI':
			plot = self._plot_sbvpi
		else:
			raise ValueError(f"Unsupported dataset: {self.dataset}")

		if self.save:
			os.makedirs(self.save, exist_ok=True)
		else:
			plt.ion()

		plt.rcParams['font.family'] = self.extra.get('font_family', 'Times New Roman')
		plt.rcParams['font.weight'] = 'normal'
		plt.rcParams['font.size'] = self.extra.get('font_size', 48)
		plt.rcParams['figure.figsize'] = (20, 10)
		#formatter = tick.FuncFormatter(lambda x, _: np.format_float_positional(x, precision=3, trim='-'))

		plot()

		if not self.save:
			plt.ioff()
			plt.show()

	def _plot_mobius(self):
		from eyez.data.sets.mobius import MOBIUS

		dont_plot = smap(str.lower, self.extra.get('dont_plot', []))

		labels = {
			'Gender': {'m': "Male", 'f': "Female"},
			'Colour': {'brown': "Brown", 'green': "Green", 'blue': "Blue", 'gray': "Gray"},
			'Aids': {'n': "None", 'g': "Glasses", 'l': "Lenses"},
			'Allergies': {'n': "None", 'pollen': "Pollen", 'other': "Other"}
		} | {
			attr: {False: "No", True: "Yes"}
			for attr in ('Smoker', 'Conditions', 'Drops')
		}

		if self.check_masks or self.y_data == '# Images':
			dataset = MOBIUS.from_dir(self.dataset, extra_info_path=self.info, discard_bad=True)
			if self.check_masks:
				dataset = MOBIUS(sample for sample in dataset if 'sclera' in sample.masks)

		if self.y_data == '# Images':
			attr_info = {
				attr: [getattr(s, attr.lower()).name.title() for s in dataset]
				for attr in ('Eye', 'Gaze', 'Light', 'Phone')
				if attr.lower() not in dont_plot
			}
		else:
			info = MOBIUS.read_extra_info(self.info)
			if self.check_masks:
				dataset = [info[id] for id in {s.id for s in dataset}]
			else:
				dataset = info.values()
			attr_info = {}

		attr_info.update({
			attr: lmap(op.attrgetter(attr.lower()), dataset)
			for attr in ('Gender', 'Age', 'Smoker')
			if attr.lower() not in dont_plot
		})
		if 'colour' not in dont_plot:
			attr_info['Colour'] = ['green' if s.colour == 'brown/green' else s.colour for s in dataset]
		if 'aids' not in dont_plot:
			attr_info['Aids'] = [s.glasses_lenses if s.glasses_lenses else 'n' for s in dataset]
		if 'conditions' not in dont_plot:
			attr_info['Conditions'] =  [bool(s.eye_conditions) for s in dataset]
		if 'drops' not in dont_plot:
			attr_info['Drops'] = [bool(s.drops) for s in dataset]
		if 'allergies' not in dont_plot:
			attr_info['Allergies'] = ['pollen' if 'pollen' in s.allergies else 'other' if s.allergies else 'n' for s in dataset]

		self._plot('MOBIUS', attr_info, labels)

	def _plot_sbvpi(self):
		#TODO
		...

	def _plot(self, name, attr_info, label_dict):
		age_bins=self.extra.get('age_bins', (20, 30, 50))

		title = self.extra.get('title')
		if title is True:
			title = f"{name} Dataset"

		for x, (attr, info) in enumerate(attr_info.items()):
			if attr == 'Age':
				bins = [[i for i in info if bin_low <= i < bin_high] for bin_low, bin_high in zip((-1,) + age_bins, age_bins + (10e6,))]
				labels = f"≤ {age_bins[0]}", *(f"{i+1}–{j}" for i, j in zip(age_bins[:-1], age_bins[1:])), f"> {age_bins[-1]}"
			else:
				if attr in label_dict:
					labels = label_dict[attr]
				else:
					labels = set(info)
				bins = [[i for i in info if i == label] for label in labels]
			if isinstance(labels, dict):
				labels = labels.values()

			#if attr == 'Colour':
			#	colours = labels.keys()
			#else:
			#	colours = self.extra.get('colours', self.extra.get('colors', ('red', 'green', 'blue', 'orange', 'purple', 'yellow', 'gray', 'brown', 'black')))
			colours = CMAP(np.linspace(0, 1, len(bins)))

			# Pie graph
			plt.figure(f'{attr} Pie')
			_, texts = plt.pie(lmap(len, bins), labels=[f"{label}\n#{len(bin)}" for label, bin in zip(labels, bins)], colors=colours, labeldistance=.6)
			for t, c in zip(texts, colours):
				t.set_horizontalalignment('center')
				t.set_color('lightgray' if .299 * c[0] + .587 * c[1] + .114 * c[2] < .5 else 'black')
			plt.margins(0)
			if title:
				plt.title(title)
			plt.tight_layout(pad=0)
			if self.save:
				plt.savefig(self.save/f'Pie - {attr}.eps', bbox_inches='tight')
				plt.close(f'{attr} Pie')
			else:
				plt.draw()

			# Bar graph
			plt.figure(f'{attr} Bar')
			bar = plt.bar(range(len(bins)), lmap(len, bins), tick_label=list(labels), color=colours)
			texts = plt.bar_label(bar, [f"#{len(bin)}" for bin in bins], label_type='center')
			for t, c in zip(texts, colours):
				t.set_color('lightgray' if .299 * c[0] + .587 * c[1] + .114 * c[2] < .5 else 'black')
			plt.margins(0)
			if title:
				plt.title(title)
			plt.tight_layout(pad=0)
			if self.save:
				plt.savefig(self.save/f'Bar - {attr}.eps', bbox_inches='tight')
				plt.close(f'{attr} Bar')
			else:
				plt.draw()

			# Multi-variate bar graph
			plt.figure('Multivariate')
			y = 0
			rotation = 45 if any(len(label) > 5 for label in labels) else None
			for bin, label, c in zip(bins, labels, colours):
				current_y = len(bin)
				plt.bar(x, current_y, bottom=y, color=c)
				plt.text(x, y + current_y // 2, label, ha='center', va='center', rotation=rotation, color='lightgray' if .299 * c[0] + .587 * c[1] + .114 * c[2] < .5 else 'black')
				y += current_y

		# Save multi-variate bar graph at the end
		plt.figure('Multivariate')
		plt.margins(0)
		if title:
			plt.title(title)
		plt.xticks(range(len(attr_info)), attr_info.keys(), rotation=60, ha='right', rotation_mode='anchor')
		plt.yticks(np.linspace(0, len(attr_info['Age']), 6, dtype=int))
		plt.grid(axis='y')
		plt.tight_layout(pad=0)
		if self.save:
			plt.savefig(self.save/'Multi-variate.eps', bbox_inches='tight')
		else:
			plt.draw()

	# Not functional, just leaving here in case we need it
	def _plot_pandas(self, name, info):
		import pandas as pd
		df = pd.DataFrame(info)

		# Deselect "Age" and select all remaining columns
		counts = df.filter(regex=r'[^Age]').apply(pd.Series.value_counts)
		# Bin age data and count
		age_data = df.groupby(pd.cut(df['Age'], bins=5))['Age'].count()

		_, ax = plt.subplots()
		pd.concat([counts, age_data]).rename(columns={0: "Age"}).T.plot(kind='bar', stacked=True, ax=ax)
		#ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))

		plt.margins(0)
		plt.title(name)
		plt.yticks(np.linspace(0, age_data.sum(), 6, dtype=int))
		plt.grid(axis='y')
		plt.tight_layout(pad=0)
		if self.save:
			plt.savefig(self.save/f'{name}.eps', bbox_inches='tight')
		else:
			plt.draw()


	# Make this class callable with arguments too without cluttering the __call__ method
	def run(self, *args, **kw):
		# Paths can be passed as varargs (without explicit names)
		kw.update(dict(zip(self._paths, map(Path, args))))

		# Update with passed parameters
		for arg, value in list(kw.items()):
			if arg in self:
				self[arg] = value
				del kw[arg]
		self.extra.update(kw)

		return self()

	# Support for *-unpacking arguments
	def __iter__(self):
		# As above, only Paths are available as varargs
		return iter(self._paths)

	# Support for **-unpacking arguments
	def keys(self):
		return self.args().keys()

	#TEMPLATE: CLI arguments (don't need to touch this if you only have paths, bools, and choices)
	def process_command_line_options(self):
		self._ap = argparse.ArgumentParser(description="Copy files selectively to a new directory.")

		for attr, (_, help, *_) in self._paths.items():
			self._ap.add_argument(attr, type=Path, nargs='?', default=self[attr], help=help.lower())
		for attr, (_, help, *flags) in self._bools.items():
			name_flag = '--' + attr.replace("_", "-")
			if name_flag not in flags:
				flags.append(name_flag)
			self._add_bool_arg(*flags, default=self[attr], help=help.lower())
		for attr, (_, choices, type_, help, *flags) in self._choices.items():
			name_flag = '--' + attr.replace("_", "-")
			if name_flag not in flags:
				flags.append(name_flag)
			self._ap.add_argument(*flags, type=type_, default=self[attr], choices=choices, help=help.lower())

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
	#TEMPLATE: GUI for arguments (don't need to touch this if you only have paths, bools, and choices)
	def __init__(self, argspace, *args, **kw):
		super().__init__(*args, **kw)
		self.args = argspace
		self.ok = False

		frame = Frame(self)
		frame.pack(fill=BOTH, expand=YES)

		self.path_vars = {}
		for path_attr, (_, help, *exts) in self.args._paths.items():
			self.path_vars[path_attr] = PathVar(value=self.args[path_attr])
			path_frame = Frame(frame)
			lbl = Label(path_frame, text=f"{path_attr.title().replace('_', ' ')}:")
			lbl.pack(side=LEFT)
			txt = Entry(path_frame, width=60, textvariable=self.path_vars[path_attr])
			txt.pack(side=LEFT, fill=X, expand=YES)
			command = partial(self._browse_file, self.path_vars[path_attr], exts) if exts else partial(self._browse_dir, self.path_vars[path_attr])
			btn = Button(path_frame, text="Browse", command=command)
			btn.pack(side=LEFT)
			ToolTip(lbl, help)
			ToolTip(txt, help)
			ToolTip(btn, help)
			path_frame.pack(fill=X, expand=YES)

		chk_frame = Frame(frame)
		self.bool_vars = {}
		for bool_attr, (_, help, *_) in self.args._bools.items():
			self.bool_vars[bool_attr] = BooleanVar(value=self.args[bool_attr])
			if len(help) <= 80:
				chk = Checkbutton(chk_frame, text=help, variable=self.bool_vars[bool_attr])
			else:
				chk = Checkbutton(chk_frame, text=bool_attr.title().replace('_', ' '), variable=self.bool_vars[bool_attr])
				ToolTip(chk, help)
			chk.pack(side=LEFT, fill=X)
		chk_frame.pack(fill=X, expand=YES)

		self.choice_vars = {}
		for choice_attr, (_, choices, type_, help, *_) in self.args._choices.items():
			var_type = IntVar if type_ is int else DoubleVar if type_ is float else StringVar
			self.choice_vars[choice_attr] = var_type(value=self.args[choice_attr])
			rad_frame = Frame(frame)
			text = help if len(help) <= 20 else choice_attr.title().replace('_', ' ')
			text += ":"
			lbl = Label(rad_frame, text=text)
			lbl.pack(side=LEFT)
			for choice in choices:
				rad = Radiobutton(rad_frame, text=choice, variable=self.choice_vars[choice_attr], value=choice)
				rad.pack(side=LEFT)
			rad_frame.pack(fill=X, expand=YES)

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

	#TEMPLATE: Setting arguments from GUI (don't need to touch this if you only have paths, bools, and choices)
	def confirm(self):
		for path_attr, var in self.path_vars.items():
			self.args[path_attr] = var.get()
		for bool_attr, var in self.bool_vars.items():
			self.args[bool_attr] = var.get()
		for choice_attr, var in self.choice_vars.items():
			self.args[choice_attr] = var.get()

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

	main.run()

else:
	# Make module callable (python>=3.5)
	make_module_callable(__name__, Main())
