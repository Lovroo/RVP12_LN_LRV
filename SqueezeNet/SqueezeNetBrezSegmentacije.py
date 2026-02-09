import argparse
from ast import literal_eval
from functools import partial

from EyeZRepo import eyez
from matej import pythonpath
from matej.argparse import StoreDictPairsAction
from matej.callable import make_module_callable
from matej.collections import DotDict, ensure_iterable
from matej.gui.tkinter import ToolTip
from matej.nn.torch import Parallel
from pathlib import Path
import sys
import textwrap
from tkinter import *
from tkinter.colorchooser import askcolor
from tkinter import filedialog

ROOT = Path(__file__).absolute().parent
with pythonpath(ROOT):
	from EyeZRepo.eyez.utils import EYEZ
	if EYEZ is None:
		EYEZ = ROOT
	from EyeZRepo.eyez.data.loaders.torch import DataLoader


# Import whatever else is needed
from datetime import timedelta
import importlib
from matej import logging as mlogging
import math
import platform
from time import time
from tqdm import tqdm
from uuid import uuid4

import torch

# Import optional logging libraries
try:
	from fvcore.nn import FlopCountAnalysis
except ImportError:
	FlopCountAnalysis = None
try:
	from torchsummary import summary
except ImportError:
	summary = None
try:
	import wandb
except ImportError:
	wandb = None


# f = /asdf/vsdaj/iosad.goi
# fname = iosad.goi
# bname = iosad
# ext = .goi
# dir = /asdf/vsdaj(/)
# mask = binary or multiclass segmentation mask
# prob = greyscale probabilistic intensity map
# annotation = mask overlayed on top of raw RGB image


#pylint: disable=attribute-defined-outside-init, access-member-before-definition

#print(ROOT / 'squeezenet.py')
#TODO: Extra arguments should be split into model parameters (passed to the model builder function) and optimiser parameters (passed to the optimiser constructor).
# I should probably just make a dict of default values for the parameters of different optimisers, which I can then merge with the passed optimiser parameters.
class Main(DotDict):
	def __init__(self):
		super().__init__()

		#TEMPLATE: Program description. Either a string or a tuple of two strings (one short, one longer)
		self._description = "Train Torch Model", "Script for training a PyTorch recognition model"

		#TEMPLATE: Automatic arguments. These are added to the argument parser and GUI automatically.
		self._automatic = dict(
			# Path arguments
			# argument=PathArg(default value, help, *filetypes)
			# Default value can be None. In the GUI an empty path means a None path (not the current directory, as is the default in pathlib.Path)
			# Regarding filetypes: if directory, leave empty; if file but you don't want to give an extension list, use None; otherwise see https://stackoverflow.com/a/44403840/5769814

			model_path=PathArg(ROOT / 'squeezenet.py',
							   "Path to module that creates the torch model. The module should contain a function 'build_model(n_classes, image_size, gaze=True/False)' that returns the model."),
			train_dir=PathArg(ROOT / 'sbvpi/ucenje/train', "Directory with training images"),
			val_dir=PathArg(ROOT / 'sbvpi/ucenje/testiranje', "Directory with validation images"),
			save_dir=PathArg(ROOT / 'exts', "Directory to save model weights"),
			log_file=PathArg(None, "File to log to (if not specified, will log to stdout)"),
			save_suffix=PathArg(None, "Path to come after the model name when saving", '--save-suffix'),

			# Boolean arguments
			# argument=BoolArg(default value, help, *possible additional argument flags)
			# Passing any of the *flags with a value (e.g. -o True) will set the argument to that value
			# Passing any of the *flags without a value (e.g. -o) will toggle (flip) the default argument value
			# Passing --argument-name and --no-argument-name (e.g. --no-overwrite), which are added automatically, will always set the argument to True and False, respectively
			# Note that with these arguments you cannot combine flags like -of (you have to use -o -f instead)
			resume=BoolArg(True, "Resume training from last checkpoint", '-r'),

			# Choice arguments
			# argument=ChoiceArg(default value, (choice1, choice2, ...), help, *argument flags, choice_descriptions=(), type=None)
			# If type not passed (or None), will try to infer (int -> float -> str)
			dataset=ChoiceArg('SBVPI', ('MOBIUS', 'SBVPI'), "Dataset type (for naming pattern)", '-d', nullable=True),
			colour_mode=ChoiceArg('RGB', ('RGB', 'Gray'), "What kind of input the model expects", '-c'),
			optimiser=ChoiceArg('RMSprop', ('Adam', 'SGD', 'RMSprop', 'Adagrad'), "Optimiser to use (optimiser arguments other than LR can be passed as -O extra args)", '-o'),

			# Single number arguments
			# argument=NumberArg(default value, (min, max, step), help, *argument flags, type=None, gui_type='slider')
			# If type not passed (or None), will try to infer (int -> float). gui_type can be 'slider' or 'spinbox'
			num_classes=NumberArg(120, (1, 1000, 1), "Number of identities in the dataset", '-n', gui_type='spinbox'),  #TODO: Change max to None when supported
			epochs=NumberArg(200, (1, 1000, 1), "Maximum number of epochs to train", '-E', gui_type='spinbox'),  #TODO: Change max to None when supported,
			save_freq=NumberArg(0, (0, 100, 1), "Save model weights every n epochs (if 0, only the best and final model will be saved)", '-f', gui_type='spinbox'),  #TODO: Change max to None when supported
			batch_size=NumberArg(16, (1, 1024, 1), "Batch size", '-b', gui_type='spinbox'),  #TODO: Change max to None when supported
			num_workers=NumberArg(8, (1, 64, 1), "Number of workers for data loading (ignored on Windows)", '-w', gui_type='spinbox'),  #TODO: Change max to None when supported
			early_stopping=NumberArg(20, (0, 100, 1), "Stop training if validation hasn't improved in these many epochs (if 0, the training will be carried out fully)", '--early-stopping-epochs', gui_type='spinbox'),  #TODO: Change max to None when supported
			size=NumberArg(400, (16, 1600, 1), "Image size", '-s', gui_type='spinbox'),  #TODO: Change max to None when supported
			alpha=NumberArg(.5, (0, 1, 0.1), "Weight of the identity loss relative to the gaze loss (if 1, will only train to predict identity). This parameter will be automatically balanced relative to the number of classes.", '-a'),  #TODO: Change max to None when supported
			rotate=NumberArg(15, (0, 180, 1), "Maximum augmentation rotation angle in degrees", '-R'),
			translate=NumberArg(.1, (0, 1, .05), "Maximum augmentation translation factor as a fraction of image size", '-T'),
			scale=NumberArg(1.2, (1, 10, .05), "Maximum augmentation scale factor (rescaling will be done with factor in range [1/S, S])", '-S'),
			shear=NumberArg(5, (0, 75, 1), "Maximum augmentation shear angle in degrees", '-SH'),
			brightness=NumberArg(.1, (0, 1, .05), "Maximum augmentation brightness jitter factor", '-B'),
			contrast=NumberArg(.05, (0, 1, .05), "Maximum augmentation contrast jitter factor", '-C'),
			lr=NumberArg(1e-5, (1e-9, 1), "Initial learning rate", '-l'),
			final_lr=NumberArg(0, (0, 1), "Final learning rate (if 0, will not use a scheduler)", '-L', type_=float),

			# Colour arguments
			# argument=ColourArg(default value, help, *argument flags)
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

		# Extra keyword arguments passed in with -M and -O flags or in extra Key-Value frames in the GUI
		self.model_kw = {}
		self.opt_kw = {}

	##############################
	# MAIN CODE                  #
	##############################

	def __call__(self):
		# Set up logging
		handlers = mlogging.console_handler_combo() if self.log_file is None else mlogging.tee_handler_combo(self.log_file)
		self._logger = mlogging.QueueLogger(__file__, *handlers)

		# Check dirs
		if not self.train_dir.is_dir():
			raise ValueError(f"Training directory {self.train_dir} does not exist")
		if not self.val_dir.is_dir():
			raise ValueError(f"Validation directory {self.val_dir} does not exist")

		# Define training parameters
		gaze = self.alpha < 1
		if self.colour_mode.lower() == 'gray':
			self.colour_mode = 'L'
		channels = len(self.colour_mode)

		# Import model
		model = self._load_model(channels, gaze, **self.model_kw)
		if summary is not None:
			summary(model, (channels, self.size, self.size), batch_size=self.batch_size, device='cuda')
		if FlopCountAnalysis is not None:
			flops = FlopCountAnalysis(model, torch.randn(1, channels, self.size, self.size).to("mps"))
			self._logger.info(f"GFLOPs (single batch-size 1 forward pass): {flops.total() / 1e9:.2f}")
		model_name = type(model).__name__

		# Load training and validation data
		if self.dataset.lower() == 'none':
			self.dataset = 'Dataset'
		ds_type = getattr(eyez.data.sets, self.dataset)
		train_loader = self._build_dataloader(ds_type, True, gaze)
		val_loader = self._build_dataloader(ds_type, False, gaze)

		# Define loss function, optimizer, and LR scheduler
		criterion = torch.nn.CrossEntropyLoss()
		if gaze:
			criterion_gaze = torch.nn.CrossEntropyLoss()
			balance = math.log(self.num_classes) / math.log(4)  # Balance loss components by number of classes: https://stats.stackexchange.com/a/341790/130181
		optimiser = getattr(torch.optim, self.optimiser)(model.parameters(), lr=self.lr, **self.opt_kw)
		scheduler = torch.optim.lr_scheduler.MultiStepLR(optimiser, milestones=[30,80], gamma=0.1)

		# Load checkpoint if one exists
		save_dir = self.save_dir/model_name
		if self.save_suffix:
			save_dir /= self.save_suffix
		save_dir.mkdir(parents=True, exist_ok=True)
		model_name = model_name.lower()
		for version in ('version', 'v', 'ver', 'V'):
			if version in self.model_kw:
				model_name += str(self.model_kw[version])
		if gaze:
			model_name += '-gaze'
		ckpt_weights = save_dir/f'{model_name}-final.pkl'
		ckpt_state = save_dir/f'{model_name}-state.pkl'
		best_weights = save_dir/f'{model_name}-best.pkl'
		if self.resume and ckpt_weights.is_file() and ckpt_state.is_file():
			self._logger.info(f"Loading checkpoint from {ckpt_weights} ...")
			ckpt = torch.load(ckpt_state)
			model.load_state_dict(torch.load(ckpt_weights))
			optimiser.load_state_dict(ckpt['optimizer'])
			scheduler.load_state_dict(ckpt['scheduler'])
			best_val_accuracy = ckpt['accuracy']
			epochs_since_improvement = ckpt['epochs_since_improvement']
			starting_epoch = ckpt['epoch'] + 1
			uuid = ckpt['uuid']
		else:
			self._logger.info("Checkpoint not found or fresh training requested, starting from scratch ...")
			best_val_accuracy = 0
			epochs_since_improvement = 0
			starting_epoch = 0
			uuid = str(uuid4())

		# Initialize wandb
		if wandb is not None:
			wandb.init(project="Train Recognition", name=model_name, config=self.args(), dir=ROOT/'.wandb', resume='allow', id=uuid)

		# Train the model
		epochs = range(starting_epoch, self.epochs)
		if self.log_file is not None:
			epochs = tqdm(epochs, desc="Training model")
		start_time = time()
		for epoch in epochs:
			# Train for one epoch
			epoch_time = time()
			for images, labels in tqdm(train_loader, desc=f"Training epoch {epoch+1}", leave=False):
				if gaze:
					labels, labels_gaze = labels
					labels_gaze = labels_gaze.to("mps")
				images, labels = images.to("mps"), labels.to("mps")
				optimiser.zero_grad()
				outputs = model(images)
				if gaze:
					outputs, outputs_gaze = outputs
					loss_gaze = balance * (1 - self.alpha) * criterion_gaze(outputs_gaze, labels_gaze)
				else:
					loss_gaze = 0
				loss_id = self.alpha * criterion(outputs, labels)
				loss = loss_id + loss_gaze
				loss.backward()
				optimiser.step()
				scheduler.step()# !!! SCHEDULER DISABLED
			train_time = time()

			# Evaluate the model on the validation set
			with torch.no_grad():
				total_correct = 0
				total_samples = 0
				for images, labels in tqdm(val_loader, desc=f"Validating epoch {epoch+1}", leave=False):
					images, labels = images.to("mps"), labels.to("mps")
					outputs = model(images)
					if gaze:
						outputs, _ = outputs
					_, predicted = torch.max(outputs.data, 1)
					total_samples += labels.size(0)
					total_correct += (predicted == labels).sum().item()

				val_accuracy = 100 * total_correct / total_samples
				val_time = time()

			# Log training and validation statistics
			total_time = timedelta(seconds=round(val_time - epoch_time))
			val_time = timedelta(seconds=round(val_time - train_time))
			train_time = timedelta(seconds=round(train_time - epoch_time))
			if gaze:
				train_loss = f"Training Loss (ID + Gaze): {loss.item():.3f} ({loss_id.item():.3f} + {loss_gaze.item():.3f})"
			else:
				train_loss = f"Training Loss: {loss.item():.3f}"
			self._logger.info(f"Epoch [{epoch+1}/{self.epochs}], Validation Accuracy: {val_accuracy:.2f}%, {train_loss}, Epoch Time (Training + Validation): {total_time} ({train_time} + {val_time})")
			if wandb is not None:
				log_dict = {"Training Loss": loss.item(), "Validation Accuracy": val_accuracy}
				if gaze:
					log_dict |= {"ID Loss": loss_id.item(), "Gaze Loss": loss_gaze.item()}
				wandb.log(log_dict)

			# Save the model weights and training state for this checkpoint (so we can continue training later)
			torch.save(model.state_dict(), ckpt_weights)
			torch.save({
				'optimizer': optimiser.state_dict(),
				'scheduler': scheduler.state_dict(),
				'epoch': epoch,
				'accuracy': best_val_accuracy,
				'epochs_since_improvement': epochs_since_improvement,
				'uuid': uuid
			}, ckpt_state)

			# Save model weights
			if self.save_freq and (epoch + 1) % self.save_freq == 0:
				torch.save(model.state_dict(), save_dir/f'{model_name}-{epoch+1}.pkl')

			if val_accuracy > best_val_accuracy:
				# Save the best model weights
				best_val_accuracy = val_accuracy
				torch.save(model.state_dict(), best_weights)
				epochs_since_improvement = 0
			else:
				# Stop training if there is no improvement for N epochs
				epochs_since_improvement += 1
				if self.early_stopping and epochs_since_improvement >= self.early_stopping:
					self._logger.info(f"No improvement for {self.early_stopping} epochs, stopping training")
					break

		self._logger.info(f"Training complete in {timedelta(seconds=round(time() - start_time))}")
		self._logger.info(f"Best validation accuracy: {best_val_accuracy:.2f}%")
		return best_val_accuracy

	def _load_model(self, channels, gaze, **kw):
		with pythonpath(self.model_path.parent):
			model_module = importlib.import_module(self.model_path.stem)
		for getter in ('build_model', 'get_model', 'model', 'build', 'MODEL') + (*self.model_path.parent.parts, self.model_path.stem):  # In case the model name is in the path
			if hasattr(model_module, getter):
				model = getattr(model_module, getter)
				if isinstance(model, torch.nn.Module):
					pass
				elif isinstance(model, (torch.nn.parallel.DistributedDataParallel, torch.nn.parallel.DataParallel)):
					model = model.module
				elif callable(model):
					try:
						# Accepts size as c x w x h or c x h x w
						model = model(self.num_classes, (channels, self.size, self.size), gaze=gaze, **kw)
					except ValueError:
						try:
							# Accepts size as w x h or h x w
							model = model(self.num_classes, (self.size, self.size), gaze=gaze, **kw)
						except ValueError:
							# Accepts size as h = w
							model = model(self.num_classes, self.size, gaze=gaze, **kw)
					except TypeError:
						# No size argument
						model = model(self.num_classes, gaze=gaze, **kw)
				else:
					self._logger.warn(f"{getter} found but is not a model, model wrapper, or builder function. Skipping ...")
					continue
				break
		return model.to("mps")

	def _build_dataloader(self, dataset_type, train=True, gaze=False):
		dataset = dataset_type.from_dir(self.train_dir if train else self.val_dir, mask_dir=False)
		train_args = dict(
			rotate=self.rotate, translate=self.translate, scale=self.scale, shear=self.shear,  # Affine augmentation
			brightness_jitter=self.brightness, contrast_jitter=self.contrast,  # Colour augmentation
			label_attributes=('label', 'gaze') if gaze else None,  # We only use ID accuracy in validation so we only need gaze labels in training
		) if train else {}
		num_workers = 0 if platform.system().lower() == 'windows' else self.num_workers  # num_workers>0 currently doesn't work on Windows
		return DataLoader(
			dataset,
			batch_size=self.batch_size,
			image_size=self.size,
			shuffle=train,
			num_workers=num_workers,
			**train_args
		)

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
		kw.update(dict(zip(self._varargs, args)))

		# Update with passed parameters
		for arg, value in list(kw.items()):
			if arg in self:
				self[arg] = value
				del kw[arg]
			# Assume any remaining arguments are model parameters
			self.model_kw.update(kw)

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
			if isinstance(arg, PathArg) and not arg.flags:
				arg.flags = [attr]
			else:
				name_flag = '--' + attr.replace("_", "-")
				if name_flag not in arg.flags:
					arg.flags = (name_flag, *arg.flags)
			arg.add_to_ap(ap)

		#TEMPLATE: Add your manual arguments here
		# ap.add_argument('-c', '--complicated-argument', nargs=2, help="this is a complicated argument")
		ap.add_argument('-F', '--full', dest='early_stopping', action='store_const', const=0, help="execute training in full, without early stopping (equivalent to --early-stopping 0)")

		ap.add_argument('--gui', '--force-gui', dest='_force_gui', action='store_true', help="force GUI (while keeping existing arguments)")
		ap.add_argument('-M', '--model', '--model-arg', '--model-kw', dest='model_kw', nargs='+', metavar=("KEY VALUE"), action=StoreDictPairsAction, help="any extra keyword-value argument pairs to pass to the model loader (such as model version). If the argument name is of the form '_h_arg', this will instead create a hyperparameter with the name 'arg'")
		ap.add_argument('-O', '--optimiser-arg', '--optimiser-kw', dest='opt_kw', nargs='+', metavar=("KEY VALUE"), action=StoreDictPairsAction, help="any extra keyword-value argument pairs to pass to the optimiser (such as momentum). If the argument name is of the form '_h_arg', this will instead create a hyperparameter with the name 'arg'")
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
				command = partial(self._browse_dir, self.auto_vars[attr])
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
				var_type = IntVar if arg._t is int else DoubleVar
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

		self.model_frame = ExtraFrame("model", self.frame)
		for key, value in self.args.model_kw.items():
			self.model_frame.add_pair(key, str(value))
		self.model_frame.pack(fill=X, expand=YES)

		self.opt_frame = ExtraFrame("optimiser", self.frame)
		for key, value in self.args.opt_kw.items():
			self.opt_frame.add_pair(key, str(value))
		self.opt_frame.pack(fill=X, expand=YES)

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

		self.args.model_kw.clear()
		for kw in self.model_frame.pairs:
			key, value = kw.key_txt.get(), kw.value_txt.get()
			if key:
				d = self.args if key in self.args else self.args.model_kw
				try:
					d[key] = literal_eval(value)
				except ValueError:
					d[key] = value

		self.args.opt_kw.clear()
		for kw in self.opt_frame.pairs:
			key, value = kw.key_txt.get(), kw.value_txt.get()
			if key:
				d = self.args if key in self.args else self.args.opt_kw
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
	def __init__(self, name, *args, **kw):
		super().__init__(*args, **kw)
		self.pairs = []

		self.key_lbl = Label(self, width=30, text="Key", anchor='w')
		self.value_lbl = Label(self, width=30, text="Value", anchor='w')

		self.add_btn = Button(self, text="+", command=self.add_pair)
		self.add_btn.grid()
		ToolTip(self.add_btn, f"Add a new {name} key-value pair")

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
	def __init__(self, default, help, *flags, nullable=None, null_phrases=('', 'none'), gui_name=None):
		self.default = default
		self.help = help
		self.flags = flags
		self.name = gui_name
		self.nullable = nullable
		self.null_phrases = null_phrases
		if default is None:
			if self.nullable is False:
				raise ValueError("Cannot have a None default value for a non-nullable argument")
			self.nullable = True

	type = str

	def _type(self, x):
		if x is None or x.lower() in self.null_phrases:
			return None
		return self.type(x)

	def add_to_ap(self, ap):
		ap.add_argument(*self.flags, type=self._type, nargs='?', default=self.default, help=self.help.lower())


class StrArg(_AutoArg):
	pass


class PathArg(_AutoArg):
	type = Path


class BoolArg(_AutoArg):
	def add_to_ap(self, ap):
		name = next((arg for arg in self.flags if arg[:2] == '--'), self.flags[0]).strip('-')
		help = self.help.lower()

		no_f = lambda arg: '--no-' + arg.strip('-') if arg[:2] == '--' else None
		str_to_bool = lambda s: s.lower() in {'true', 'yes', 't', 'y', '1'}

		group = ap.add_mutually_exclusive_group()
		group.add_argument(*self.flags, dest=name, nargs='?', default=self.default, const=not self.default, type=str_to_bool, help=help)
		group.add_argument(*filter(None, map(no_f, self.flags)), dest=name, action='store_false', help="do not " + help)


class ChoiceArg(_AutoArg):
	def __init__(self, default, choices, help, *flags, choice_descriptions=(), type_=None, **kw):
		super().__init__(default, help, *flags, **kw)
		self.choices = choices
		self.choice_descriptions = choice_descriptions
		self.type = type_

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
	def __init__(self, default, range, help, *flags, type_=None, gui_type='slider', **kw):
		super().__init__(default, help, *flags, **kw)
		self._t = type_
		if self._t is None:
			self._t = int if all(int(x) == x for x in range) else float
		self.min, self.max = range[:2]
		self.step = range[2] if len(range) > 2 else 1 if self._t is int else .01
		self.range = self.min, self.max, self.step
		self.gui_type = gui_type

	def type(self, x):
		x = self._t(x)
		if not self.min <= x <= self.max:
			raise argparse.ArgumentTypeError(f"{self.flags[0]} {x} should be between {self.min} and {self.max}")
		return x

	def add_to_ap(self, ap):
		ap.add_argument(*self.flags, type=self._type, default=self.default, help=self.help.lower() + f" [{self.min} <= x <= {self.max}]")


class ColourArg(_AutoArg):
	def type(self, x):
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
	make_module_callable(__name__, Main.run)
import argparse
from ast import literal_eval
from functools import partial

from EyeZRepo import eyez
from matej import pythonpath
from matej.argparse import StoreDictPairsAction
from matej.callable import make_module_callable
from matej.collections import DotDict, ensure_iterable
from matej.gui.tkinter import ToolTip
from matej.nn.torch import Parallel
from pathlib import Path
import sys
import textwrap
from tkinter import *
from tkinter.colorchooser import askcolor
from tkinter import filedialog

ROOT = Path(__file__).absolute().parent
with pythonpath(ROOT):
	from EyeZRepo.eyez.utils import EYEZ
	if EYEZ is None:
		EYEZ = ROOT
	from EyeZRepo.eyez.data.loaders.torch import DataLoader


# Import whatever else is needed
from datetime import timedelta
import importlib
from matej import logging as mlogging
import math
import platform
from time import time
from tqdm import tqdm
from uuid import uuid4

import torch

# Import optional logging libraries
try:
	from fvcore.nn import FlopCountAnalysis
except ImportError:
	FlopCountAnalysis = None
try:
	from torchsummary import summary
except ImportError:
	summary = None
try:
	import wandb
except ImportError:
	wandb = None


# f = /asdf/vsdaj/iosad.goi
# fname = iosad.goi
# bname = iosad
# ext = .goi
# dir = /asdf/vsdaj(/)
# mask = binary or multiclass segmentation mask
# prob = greyscale probabilistic intensity map
# annotation = mask overlayed on top of raw RGB image


#pylint: disable=attribute-defined-outside-init, access-member-before-definition

#print(ROOT / 'squeezenet.py')
#TODO: Extra arguments should be split into model parameters (passed to the model builder function) and optimiser parameters (passed to the optimiser constructor).
# I should probably just make a dict of default values for the parameters of different optimisers, which I can then merge with the passed optimiser parameters.
class Main(DotDict):
	def __init__(self):
		super().__init__()

		#TEMPLATE: Program description. Either a string or a tuple of two strings (one short, one longer)
		self._description = "Train Torch Model", "Script for training a PyTorch recognition model"

		#TEMPLATE: Automatic arguments. These are added to the argument parser and GUI automatically.
		self._automatic = dict(
			# Path arguments
			# argument=PathArg(default value, help, *filetypes)
			# Default value can be None. In the GUI an empty path means a None path (not the current directory, as is the default in pathlib.Path)
			# Regarding filetypes: if directory, leave empty; if file but you don't want to give an extension list, use None; otherwise see https://stackoverflow.com/a/44403840/5769814

			model_path=PathArg(ROOT / 'squeezenet.py',
							   "Path to module that creates the torch model. The module should contain a function 'build_model(n_classes, image_size, gaze=True/False)' that returns the model."),
			train_dir=PathArg(ROOT / 'sbvpi/ucenje/train', "Directory with training images"),
			val_dir=PathArg(ROOT / 'sbvpi/ucenje/testiranje', "Directory with validation images"),
			save_dir=PathArg(ROOT / 'exts', "Directory to save model weights"),
			log_file=PathArg(None, "File to log to (if not specified, will log to stdout)"),
			save_suffix=PathArg(None, "Path to come after the model name when saving", '--save-suffix'),

			# Boolean arguments
			# argument=BoolArg(default value, help, *possible additional argument flags)
			# Passing any of the *flags with a value (e.g. -o True) will set the argument to that value
			# Passing any of the *flags without a value (e.g. -o) will toggle (flip) the default argument value
			# Passing --argument-name and --no-argument-name (e.g. --no-overwrite), which are added automatically, will always set the argument to True and False, respectively
			# Note that with these arguments you cannot combine flags like -of (you have to use -o -f instead)
			resume=BoolArg(True, "Resume training from last checkpoint", '-r'),

			# Choice arguments
			# argument=ChoiceArg(default value, (choice1, choice2, ...), help, *argument flags, choice_descriptions=(), type=None)
			# If type not passed (or None), will try to infer (int -> float -> str)
			dataset=ChoiceArg('SBVPI', ('MOBIUS', 'SBVPI'), "Dataset type (for naming pattern)", '-d', nullable=True),
			colour_mode=ChoiceArg('RGB', ('RGB', 'Gray'), "What kind of input the model expects", '-c'),
			optimiser=ChoiceArg('RMSprop', ('Adam', 'SGD', 'RMSprop', 'Adagrad'), "Optimiser to use (optimiser arguments other than LR can be passed as -O extra args)", '-o'),

			# Single number arguments
			# argument=NumberArg(default value, (min, max, step), help, *argument flags, type=None, gui_type='slider')
			# If type not passed (or None), will try to infer (int -> float). gui_type can be 'slider' or 'spinbox'
			num_classes=NumberArg(120, (1, 1000, 1), "Number of identities in the dataset", '-n', gui_type='spinbox'),  #TODO: Change max to None when supported
			epochs=NumberArg(200, (1, 1000, 1), "Maximum number of epochs to train", '-E', gui_type='spinbox'),  #TODO: Change max to None when supported,
			save_freq=NumberArg(0, (0, 100, 1), "Save model weights every n epochs (if 0, only the best and final model will be saved)", '-f', gui_type='spinbox'),  #TODO: Change max to None when supported
			batch_size=NumberArg(16, (1, 1024, 1), "Batch size", '-b', gui_type='spinbox'),  #TODO: Change max to None when supported
			num_workers=NumberArg(8, (1, 64, 1), "Number of workers for data loading (ignored on Windows)", '-w', gui_type='spinbox'),  #TODO: Change max to None when supported
			early_stopping=NumberArg(20, (0, 100, 1), "Stop training if validation hasn't improved in these many epochs (if 0, the training will be carried out fully)", '--early-stopping-epochs', gui_type='spinbox'),  #TODO: Change max to None when supported
			size=NumberArg(400, (16, 1600, 1), "Image size", '-s', gui_type='spinbox'),  #TODO: Change max to None when supported
			alpha=NumberArg(.5, (0, 1, 0.1), "Weight of the identity loss relative to the gaze loss (if 1, will only train to predict identity). This parameter will be automatically balanced relative to the number of classes.", '-a'),  #TODO: Change max to None when supported
			rotate=NumberArg(15, (0, 180, 1), "Maximum augmentation rotation angle in degrees", '-R'),
			translate=NumberArg(.1, (0, 1, .05), "Maximum augmentation translation factor as a fraction of image size", '-T'),
			scale=NumberArg(1.2, (1, 10, .05), "Maximum augmentation scale factor (rescaling will be done with factor in range [1/S, S])", '-S'),
			shear=NumberArg(5, (0, 75, 1), "Maximum augmentation shear angle in degrees", '-SH'),
			brightness=NumberArg(.1, (0, 1, .05), "Maximum augmentation brightness jitter factor", '-B'),
			contrast=NumberArg(.05, (0, 1, .05), "Maximum augmentation contrast jitter factor", '-C'),
			lr=NumberArg(1e-5, (1e-9, 1), "Initial learning rate", '-l'),
			final_lr=NumberArg(0, (0, 1), "Final learning rate (if 0, will not use a scheduler)", '-L', type_=float),

			# Colour arguments
			# argument=ColourArg(default value, help, *argument flags)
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

		# Extra keyword arguments passed in with -M and -O flags or in extra Key-Value frames in the GUI
		self.model_kw = {}
		self.opt_kw = {}

	##############################
	# MAIN CODE                  #
	##############################

	def __call__(self):
		# Set up logging
		handlers = mlogging.console_handler_combo() if self.log_file is None else mlogging.tee_handler_combo(self.log_file)
		self._logger = mlogging.QueueLogger(__file__, *handlers)

		# Check dirs
		if not self.train_dir.is_dir():
			raise ValueError(f"Training directory {self.train_dir} does not exist")
		if not self.val_dir.is_dir():
			raise ValueError(f"Validation directory {self.val_dir} does not exist")

		# Define training parameters
		gaze = self.alpha < 1
		if self.colour_mode.lower() == 'gray':
			self.colour_mode = 'L'
		channels = len(self.colour_mode)

		# Import model
		model = self._load_model(channels, gaze, **self.model_kw)
		if summary is not None:
			summary(model, (channels, self.size, self.size), batch_size=self.batch_size, device='cuda')
		if FlopCountAnalysis is not None:
			flops = FlopCountAnalysis(model, torch.randn(1, channels, self.size, self.size).to("mps"))
			self._logger.info(f"GFLOPs (single batch-size 1 forward pass): {flops.total() / 1e9:.2f}")
		model_name = type(model).__name__

		# Load training and validation data
		if self.dataset.lower() == 'none':
			self.dataset = 'Dataset'
		ds_type = getattr(eyez.data.sets, self.dataset)
		train_loader = self._build_dataloader(ds_type, True, gaze)
		val_loader = self._build_dataloader(ds_type, False, gaze)

		# Define loss function, optimizer, and LR scheduler
		criterion = torch.nn.CrossEntropyLoss()
		if gaze:
			criterion_gaze = torch.nn.CrossEntropyLoss()
			balance = math.log(self.num_classes) / math.log(4)  # Balance loss components by number of classes: https://stats.stackexchange.com/a/341790/130181
		optimiser = getattr(torch.optim, self.optimiser)(model.parameters(), lr=self.lr, **self.opt_kw)
		scheduler = torch.optim.lr_scheduler.MultiStepLR(optimiser, milestones=[30,80], gamma=0.1)

		# Load checkpoint if one exists
		save_dir = self.save_dir/model_name
		if self.save_suffix:
			save_dir /= self.save_suffix
		save_dir.mkdir(parents=True, exist_ok=True)
		model_name = model_name.lower()
		for version in ('version', 'v', 'ver', 'V'):
			if version in self.model_kw:
				model_name += str(self.model_kw[version])
		if gaze:
			model_name += '-gaze'
		ckpt_weights = save_dir/f'{model_name}-final.pkl'
		ckpt_state = save_dir/f'{model_name}-state.pkl'
		best_weights = save_dir/f'{model_name}-best.pkl'
		if self.resume and ckpt_weights.is_file() and ckpt_state.is_file():
			self._logger.info(f"Loading checkpoint from {ckpt_weights} ...")
			ckpt = torch.load(ckpt_state)
			model.load_state_dict(torch.load(ckpt_weights))
			optimiser.load_state_dict(ckpt['optimizer'])
			scheduler.load_state_dict(ckpt['scheduler'])
			best_val_accuracy = ckpt['accuracy']
			epochs_since_improvement = ckpt['epochs_since_improvement']
			starting_epoch = ckpt['epoch'] + 1
			uuid = ckpt['uuid']
		else:
			self._logger.info("Checkpoint not found or fresh training requested, starting from scratch ...")
			best_val_accuracy = 0
			epochs_since_improvement = 0
			starting_epoch = 0
			uuid = str(uuid4())

		# Initialize wandb
		if wandb is not None:
			wandb.init(project="Train Recognition", name=model_name, config=self.args(), dir=ROOT/'.wandb', resume='allow', id=uuid)

		# Train the model
		epochs = range(starting_epoch, self.epochs)
		if self.log_file is not None:
			epochs = tqdm(epochs, desc="Training model")
		start_time = time()
		for epoch in epochs:
			# Train for one epoch
			epoch_time = time()
			for images, labels in tqdm(train_loader, desc=f"Training epoch {epoch+1}", leave=False):
				if gaze:
					labels, labels_gaze = labels
					labels_gaze = labels_gaze.to("mps")
				images, labels = images.to("mps"), labels.to("mps")
				optimiser.zero_grad()
				outputs = model(images)
				if gaze:
					outputs, outputs_gaze = outputs
					loss_gaze = balance * (1 - self.alpha) * criterion_gaze(outputs_gaze, labels_gaze)
				else:
					loss_gaze = 0
				loss_id = self.alpha * criterion(outputs, labels)
				loss = loss_id + loss_gaze
				loss.backward()
				optimiser.step()
				scheduler.step()# !!! SCHEDULER DISABLED
			train_time = time()

			# Evaluate the model on the validation set
			with torch.no_grad():
				total_correct = 0
				total_samples = 0
				for images, labels in tqdm(val_loader, desc=f"Validating epoch {epoch+1}", leave=False):
					images, labels = images.to("mps"), labels.to("mps")
					outputs = model(images)
					if gaze:
						outputs, _ = outputs
					_, predicted = torch.max(outputs.data, 1)
					total_samples += labels.size(0)
					total_correct += (predicted == labels).sum().item()

				val_accuracy = 100 * total_correct / total_samples
				val_time = time()

			# Log training and validation statistics
			total_time = timedelta(seconds=round(val_time - epoch_time))
			val_time = timedelta(seconds=round(val_time - train_time))
			train_time = timedelta(seconds=round(train_time - epoch_time))
			if gaze:
				train_loss = f"Training Loss (ID + Gaze): {loss.item():.3f} ({loss_id.item():.3f} + {loss_gaze.item():.3f})"
			else:
				train_loss = f"Training Loss: {loss.item():.3f}"
			self._logger.info(f"Epoch [{epoch+1}/{self.epochs}], Validation Accuracy: {val_accuracy:.2f}%, {train_loss}, Epoch Time (Training + Validation): {total_time} ({train_time} + {val_time})")
			if wandb is not None:
				log_dict = {"Training Loss": loss.item(), "Validation Accuracy": val_accuracy}
				if gaze:
					log_dict |= {"ID Loss": loss_id.item(), "Gaze Loss": loss_gaze.item()}
				wandb.log(log_dict)

			# Save the model weights and training state for this checkpoint (so we can continue training later)
			torch.save(model.state_dict(), ckpt_weights)
			torch.save({
				'optimizer': optimiser.state_dict(),
				'scheduler': scheduler.state_dict(),
				'epoch': epoch,
				'accuracy': best_val_accuracy,
				'epochs_since_improvement': epochs_since_improvement,
				'uuid': uuid
			}, ckpt_state)

			# Save model weights
			if self.save_freq and (epoch + 1) % self.save_freq == 0:
				torch.save(model.state_dict(), save_dir/f'{model_name}-{epoch+1}.pkl')

			if val_accuracy > best_val_accuracy:
				# Save the best model weights
				best_val_accuracy = val_accuracy
				torch.save(model.state_dict(), best_weights)
				epochs_since_improvement = 0
			else:
				# Stop training if there is no improvement for N epochs
				epochs_since_improvement += 1
				if self.early_stopping and epochs_since_improvement >= self.early_stopping:
					self._logger.info(f"No improvement for {self.early_stopping} epochs, stopping training")
					break

		self._logger.info(f"Training complete in {timedelta(seconds=round(time() - start_time))}")
		self._logger.info(f"Best validation accuracy: {best_val_accuracy:.2f}%")
		return best_val_accuracy

	def _load_model(self, channels, gaze, **kw):
		with pythonpath(self.model_path.parent):
			model_module = importlib.import_module(self.model_path.stem)
		for getter in ('build_model', 'get_model', 'model', 'build', 'MODEL') + (*self.model_path.parent.parts, self.model_path.stem):  # In case the model name is in the path
			if hasattr(model_module, getter):
				model = getattr(model_module, getter)
				if isinstance(model, torch.nn.Module):
					pass
				elif isinstance(model, (torch.nn.parallel.DistributedDataParallel, torch.nn.parallel.DataParallel)):
					model = model.module
				elif callable(model):
					try:
						# Accepts size as c x w x h or c x h x w
						model = model(self.num_classes, (channels, self.size, self.size), gaze=gaze, **kw)
					except ValueError:
						try:
							# Accepts size as w x h or h x w
							model = model(self.num_classes, (self.size, self.size), gaze=gaze, **kw)
						except ValueError:
							# Accepts size as h = w
							model = model(self.num_classes, self.size, gaze=gaze, **kw)
					except TypeError:
						# No size argument
						model = model(self.num_classes, gaze=gaze, **kw)
				else:
					self._logger.warn(f"{getter} found but is not a model, model wrapper, or builder function. Skipping ...")
					continue
				break
		return model.to("mps")

	def _build_dataloader(self, dataset_type, train=True, gaze=False):
		dataset = dataset_type.from_dir(self.train_dir if train else self.val_dir, mask_dir=False)
		train_args = dict(
			rotate=self.rotate, translate=self.translate, scale=self.scale, shear=self.shear,  # Affine augmentation
			brightness_jitter=self.brightness, contrast_jitter=self.contrast,  # Colour augmentation
			label_attributes=('label', 'gaze') if gaze else None,  # We only use ID accuracy in validation so we only need gaze labels in training
		) if train else {}
		num_workers = 0 if platform.system().lower() == 'windows' else self.num_workers  # num_workers>0 currently doesn't work on Windows
		return DataLoader(
			dataset,
			batch_size=self.batch_size,
			image_size=self.size,
			shuffle=train,
			num_workers=num_workers,
			**train_args
		)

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
		kw.update(dict(zip(self._varargs, args)))

		# Update with passed parameters
		for arg, value in list(kw.items()):
			if arg in self:
				self[arg] = value
				del kw[arg]
			# Assume any remaining arguments are model parameters
			self.model_kw.update(kw)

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
			if isinstance(arg, PathArg) and not arg.flags:
				arg.flags = [attr]
			else:
				name_flag = '--' + attr.replace("_", "-")
				if name_flag not in arg.flags:
					arg.flags = (name_flag, *arg.flags)
			arg.add_to_ap(ap)

		#TEMPLATE: Add your manual arguments here
		# ap.add_argument('-c', '--complicated-argument', nargs=2, help="this is a complicated argument")
		ap.add_argument('-F', '--full', dest='early_stopping', action='store_const', const=0, help="execute training in full, without early stopping (equivalent to --early-stopping 0)")

		ap.add_argument('--gui', '--force-gui', dest='_force_gui', action='store_true', help="force GUI (while keeping existing arguments)")
		ap.add_argument('-M', '--model', '--model-arg', '--model-kw', dest='model_kw', nargs='+', metavar=("KEY VALUE"), action=StoreDictPairsAction, help="any extra keyword-value argument pairs to pass to the model loader (such as model version). If the argument name is of the form '_h_arg', this will instead create a hyperparameter with the name 'arg'")
		ap.add_argument('-O', '--optimiser-arg', '--optimiser-kw', dest='opt_kw', nargs='+', metavar=("KEY VALUE"), action=StoreDictPairsAction, help="any extra keyword-value argument pairs to pass to the optimiser (such as momentum). If the argument name is of the form '_h_arg', this will instead create a hyperparameter with the name 'arg'")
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
				command = partial(self._browse_dir, self.auto_vars[attr])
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
				var_type = IntVar if arg._t is int else DoubleVar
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

		self.model_frame = ExtraFrame("model", self.frame)
		for key, value in self.args.model_kw.items():
			self.model_frame.add_pair(key, str(value))
		self.model_frame.pack(fill=X, expand=YES)

		self.opt_frame = ExtraFrame("optimiser", self.frame)
		for key, value in self.args.opt_kw.items():
			self.opt_frame.add_pair(key, str(value))
		self.opt_frame.pack(fill=X, expand=YES)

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

		self.args.model_kw.clear()
		for kw in self.model_frame.pairs:
			key, value = kw.key_txt.get(), kw.value_txt.get()
			if key:
				d = self.args if key in self.args else self.args.model_kw
				try:
					d[key] = literal_eval(value)
				except ValueError:
					d[key] = value

		self.args.opt_kw.clear()
		for kw in self.opt_frame.pairs:
			key, value = kw.key_txt.get(), kw.value_txt.get()
			if key:
				d = self.args if key in self.args else self.args.opt_kw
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
	def __init__(self, name, *args, **kw):
		super().__init__(*args, **kw)
		self.pairs = []

		self.key_lbl = Label(self, width=30, text="Key", anchor='w')
		self.value_lbl = Label(self, width=30, text="Value", anchor='w')

		self.add_btn = Button(self, text="+", command=self.add_pair)
		self.add_btn.grid()
		ToolTip(self.add_btn, f"Add a new {name} key-value pair")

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
	def __init__(self, default, help, *flags, nullable=None, null_phrases=('', 'none'), gui_name=None):
		self.default = default
		self.help = help
		self.flags = flags
		self.name = gui_name
		self.nullable = nullable
		self.null_phrases = null_phrases
		if default is None:
			if self.nullable is False:
				raise ValueError("Cannot have a None default value for a non-nullable argument")
			self.nullable = True

	type = str

	def _type(self, x):
		if x is None or x.lower() in self.null_phrases:
			return None
		return self.type(x)

	def add_to_ap(self, ap):
		ap.add_argument(*self.flags, type=self._type, nargs='?', default=self.default, help=self.help.lower())


class StrArg(_AutoArg):
	pass


class PathArg(_AutoArg):
	type = Path


class BoolArg(_AutoArg):
	def add_to_ap(self, ap):
		name = next((arg for arg in self.flags if arg[:2] == '--'), self.flags[0]).strip('-')
		help = self.help.lower()

		no_f = lambda arg: '--no-' + arg.strip('-') if arg[:2] == '--' else None
		str_to_bool = lambda s: s.lower() in {'true', 'yes', 't', 'y', '1'}

		group = ap.add_mutually_exclusive_group()
		group.add_argument(*self.flags, dest=name, nargs='?', default=self.default, const=not self.default, type=str_to_bool, help=help)
		group.add_argument(*filter(None, map(no_f, self.flags)), dest=name, action='store_false', help="do not " + help)


class ChoiceArg(_AutoArg):
	def __init__(self, default, choices, help, *flags, choice_descriptions=(), type_=None, **kw):
		super().__init__(default, help, *flags, **kw)
		self.choices = choices
		self.choice_descriptions = choice_descriptions
		self.type = type_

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
	def __init__(self, default, range, help, *flags, type_=None, gui_type='slider', **kw):
		super().__init__(default, help, *flags, **kw)
		self._t = type_
		if self._t is None:
			self._t = int if all(int(x) == x for x in range) else float
		self.min, self.max = range[:2]
		self.step = range[2] if len(range) > 2 else 1 if self._t is int else .01
		self.range = self.min, self.max, self.step
		self.gui_type = gui_type

	def type(self, x):
		x = self._t(x)
		if not self.min <= x <= self.max:
			raise argparse.ArgumentTypeError(f"{self.flags[0]} {x} should be between {self.min} and {self.max}")
		return x

	def add_to_ap(self, ap):
		ap.add_argument(*self.flags, type=self._type, default=self.default, help=self.help.lower() + f" [{self.min} <= x <= {self.max}]")


class ColourArg(_AutoArg):
	def type(self, x):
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
	make_module_callable(__name__, Main.run)
