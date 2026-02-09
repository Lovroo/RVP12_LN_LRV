#!/usr/bin/env python3
# Always import these
from abc import abstractmethod
import argparse
from ast import literal_eval
from functools import partial
import os  # Added for os.listdir
from matej import pythonpath
from matej.argparse import StoreDictPairsAction
from matej.callable import make_module_callable
from matej.collections import DotDict, ensure_iterable
from matej.gui.tkinter import ToolTip
from pathlib import Path
import sys
import textwrap
from tkinter import *
from tkinter.colorchooser import askcolor
from tkinter import filedialog

# --- MODIFIED ROOT PATH to match your project structure ---
ROOT = Path(__file__).absolute().parent
with pythonpath(ROOT):
    # Ensure EyeZ can be found relative to the new ROOT
    sys.path.insert(0, str(ROOT.parent))  # Assuming EyeZ is in the parent of the script's directory
    from EyeZ.eyez.utils import EYEZ

    if EYEZ is None:
        EYEZ = ROOT
    import EyeZ.eyez.data.sets
    from EyeZ.eyez.data.loaders.torch import DataLoader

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


# pylint: disable=attribute-defined-outside-init, access-member-before-definition

class Main(DotDict):
    def __init__(self):
        super().__init__()
        self._description = "Train Torch Model", "Script for training a PyTorch recognition model"
        # --- Default arguments from original script ---
        self._automatic = dict(
            model_path=PathArg(ROOT / 'squeezenet.py', "Path to module that creates the torch model."),
            train_dir=PathArg(ROOT / 'sbvpi/ucenje/train', "Directory with training images"),
            val_dir=PathArg(ROOT / 'sbvpi/ucenje/val', "Directory with validation images"),
            save_dir=PathArg(ROOT / 'exts', "Directory to save model weights"),
            log_file=PathArg(None, "File to log to (if not specified, will log to stdout)"),
            save_suffix=PathArg(None, "Path to come after the model name when saving", '--save-suffix'),
            resume=BoolArg(True, "Resume training from last checkpoint", '-r'),
            dataset=ChoiceArg('SBVPI', ('MOBIUS', 'SBVPI'), "Dataset type (for naming pattern)", '-d', nullable=True),
            colour_mode=ChoiceArg('RGB', ('RGB', 'Gray'), "What kind of input the model expects", '-c'),
            optimiser=ChoiceArg('RMSprop', ('Adam', 'SGD', 'RMSprop', 'Adagrad'), "Optimiser to use", '-o'),
            num_classes=NumberArg(120, (1, 1000, 1), "Number of identities in the dataset", '-n'),
            epochs=NumberArg(200, (1, 1000, 1), "Maximum number of epochs to train", '-E'),
            save_freq=NumberArg(0, (0, 100, 1), "Save model weights every n epochs (if 0, only best/final saved)"),
            batch_size=NumberArg(16, (1, 1024, 1), "Batch size", '-b'),
            num_workers=NumberArg(8, (1, 64, 1), "Number of workers for data loading", '-w'),
            early_stopping=NumberArg(20, (0, 100, 1), "Early stopping epochs", '--early-stopping-epochs'),
            size=NumberArg(400, (16, 1600, 1), "Image size", '-s'),
            alpha=NumberArg(.5, (0, 1, 0.1), "Weight of the identity loss vs gaze loss", '-a'),
            rotate=NumberArg(15, (0, 180, 1), "Augmentation: rotation", '-R'),
            translate=NumberArg(.1, (0, 1, .05), "Augmentation: translation", '-T'),
            scale=NumberArg(1.2, (1, 10, .05), "Augmentation: scale", '-S'),
            shear=NumberArg(5, (0, 75, 1), "Augmentation: shear", '-SH'),
            brightness=NumberArg(.1, (0, 1, .05), "Augmentation: brightness", '-B'),
            contrast=NumberArg(.05, (0, 1, .05), "Augmentation: contrast", '-C'),
            lr=NumberArg(1e-5, (1e-9, 1), "Initial learning rate", '-l'),
            final_lr=NumberArg(0, (0, 1), "Final learning rate for scheduler", '-L', type_=float),
        )
        for attr, arg in self._automatic.items():
            self[attr] = arg.default
        self._varargs = [attr for attr, arg in self._automatic.items() if isinstance(arg, PathArg)]
        self._logger = None
        self.model_kw = {}
        self.opt_kw = {}

    def __call__(self):
        # Set up logging
        handlers = mlogging.console_handler_combo() if self.log_file is None else mlogging.tee_handler_combo(
            self.log_file)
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
            # --- MODIFIED from .cuda() to .to("mps") ---
            summary(model, (channels, self.size, self.size), batch_size=self.batch_size, device='mps')
        if FlopCountAnalysis is not None:
            # --- MODIFIED from .cuda() to .to("mps") ---
            flops = FlopCountAnalysis(model, torch.randn(1, channels, self.size, self.size).to("mps"))
            self._logger.info(f"GFLOPs (single batch-size 1 forward pass): {flops.total() / 1e9:.2f}")
        model_name = type(model).__name__
        # Load training and validation data
        if self.dataset and self.dataset.lower() == 'none':
            self.dataset = 'Dataset'
        ds_type = getattr(EyeZ.eyez.data.sets, self.dataset)
        train_loader = self._build_dataloader(ds_type, True, gaze)
        val_loader = self._build_dataloader(ds_type, False, gaze)
        # Define loss function, optimizer, and LR scheduler
        criterion = torch.nn.CrossEntropyLoss()
        if gaze:
            criterion_gaze = torch.nn.CrossEntropyLoss()
            balance = math.log(self.num_classes) / math.log(4)
        optimiser = getattr(torch.optim, self.optimiser)(model.parameters(), lr=self.lr, **self.opt_kw)
        # Using MultiStepLR from your first script, which is perfectly fine with a per-epoch step.
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimiser, milestones=[30, 80], gamma=0.1)

        # Use save_dir directly. Original code created a sub-folder which can be confusing.
        save_dir = self.save_dir
        save_dir.mkdir(parents=True, exist_ok=True)

        model_name = model_name.lower()
        for version in ('version', 'v', 'ver', 'V'):
            if version in self.model_kw:
                model_name += str(self.model_kw[version])
        if gaze:
            model_name += '-gaze'

        ckpt_weights = save_dir / f'{model_name}-final.pkl'
        ckpt_state = save_dir / f'{model_name}-state.pkl'
        best_weights = save_dir / f'{model_name}-best.pkl'

        if self.resume and ckpt_weights.is_file() and ckpt_state.is_file():
            self._logger.info(f"Loading checkpoint from {ckpt_weights} ...")
            # --- MODIFIED to load on CPU first then move to MPS to avoid issues ---
            ckpt = torch.load(ckpt_state, map_location='cpu')
            model.load_state_dict(torch.load(ckpt_weights, map_location='cpu'))
            model.to("mps")  # Move model to device after loading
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

        if wandb is not None:
            wandb.init(project="Train Recognition", name=model_name, config=self.args(), dir=ROOT / '.wandb',
                       resume='allow', id=uuid)

        epochs = range(starting_epoch, self.epochs)
        if self.log_file is not None:
            epochs = tqdm(epochs, desc="Training model")
        start_time = time()
        for epoch in epochs:
            model.train()  # Good practice
            epoch_time = time()
            for images, labels in tqdm(train_loader, desc=f"Training epoch {epoch + 1}", leave=False):
                # --- MODIFIED from .cuda() to .to("mps") ---
                if gaze:
                    labels_id, labels_gaze = labels
                    labels_gaze = labels_gaze.to("mps")
                else:
                    labels_id = labels
                images, labels_id = images.to("mps"), labels_id.to("mps")

                optimiser.zero_grad()
                outputs = model(images)
                if gaze:
                    outputs_id, outputs_gaze = outputs
                    loss_gaze = balance * (1 - self.alpha) * criterion_gaze(outputs_gaze, labels_gaze)
                else:
                    outputs_id = outputs
                    loss_gaze = 0
                loss_id = self.alpha * criterion(outputs_id, labels_id)
                loss = loss_id + loss_gaze
                loss.backward()
                optimiser.step()
                # --- REMOVED scheduler.step() from here. It should be per-epoch. ---

            # --- CORRECTED: Call scheduler once per epoch ---
            scheduler.step()
            train_time = time()

            model.eval()  # Good practice
            with torch.no_grad():
                total_correct = 0
                total_samples = 0
                for images, labels_id in tqdm(val_loader, desc=f"Validating epoch {epoch + 1}", leave=False):
                    # --- MODIFIED from .cuda() to .to("mps") ---
                    # Validation loader should only return one label tensor
                    images, labels_id = images.to("mps"), labels_id.to("mps")
                    outputs = model(images)
                    if gaze:
                        outputs_id, _ = outputs
                    else:
                        outputs_id = outputs
                    _, predicted = torch.max(outputs_id.data, 1)
                    total_samples += labels_id.size(0)
                    total_correct += (predicted == labels_id).sum().item()
                val_accuracy = 100 * total_correct / total_samples
                val_time = time()

            total_time = timedelta(seconds=round(val_time - epoch_time))
            val_time = timedelta(seconds=round(val_time - train_time))
            train_time = timedelta(seconds=round(train_time - epoch_time))
            if gaze:
                train_loss = f"Training Loss (ID + Gaze): {loss.item():.3f} ({loss_id.item():.3f} + {loss_gaze.item():.3f})"
            else:
                train_loss = f"Training Loss: {loss.item():.3f}"
            self._logger.info(
                f"Epoch [{epoch + 1}/{self.epochs}], Validation Accuracy: {val_accuracy:.2f}%, {train_loss}, Epoch Time (Training + Validation): {total_time} ({train_time} + {val_time})")

            if wandb is not None:
                log_dict = {"Training Loss": loss.item(), "Validation Accuracy": val_accuracy}
                if gaze:
                    log_dict |= {"ID Loss": loss_id.item(), "Gaze Loss": loss_gaze.item()}
                wandb.log(log_dict)

            torch.save(model.state_dict(), ckpt_weights)
            torch.save({
                'optimizer': optimiser.state_dict(),
                'scheduler': scheduler.state_dict(),
                'epoch': epoch,
                'accuracy': best_val_accuracy,
                'epochs_since_improvement': epochs_since_improvement,
                'uuid': uuid
            }, ckpt_state)

            if self.save_freq and (epoch + 1) % self.save_freq == 0:
                torch.save(model.state_dict(), save_dir / f'{model_name}-{epoch + 1}.pkl')
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                torch.save(model.state_dict(), best_weights)
                epochs_since_improvement = 0
            else:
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
        for getter in ('build_model', 'get_model', 'model', 'build', 'MODEL') + (*self.model_path.parent.parts,
                                                                                 self.model_path.stem):
            if hasattr(model_module, getter):
                model_fn = getattr(model_module, getter)
                # REMOVE any duplicate keys from kw
                kw = dict(kw)
                kw.pop('gaze', None)
                kw.pop('num_classes', None)
                kw.pop('n_classes', None)
                # Most common formats
                try:
                    model = model_fn(self.num_classes, (channels, self.size, self.size), gaze=gaze, **kw)
                except TypeError as e:
                    try:
                        model = model_fn(self.num_classes, (channels, self.size, self.size), **kw)
                    except TypeError:
                        # Try with n_classes, older signature
                        model = model_fn(n_classes=self.num_classes, image_size=(channels, self.size, self.size),
                                         gaze=gaze, **kw)
                # --- MODIFIED from .cuda() to .to("mps") ---
                return model.to("mps")
        raise RuntimeError("No suitable model builder found in your squeezenet module.")

    def _build_dataloader(self, dataset_type, train=True, gaze=False):
        dataset = dataset_type.from_dir(self.train_dir if train else self.val_dir, mask_dir=False)
        train_args = dict(
            rotate=self.rotate, translate=self.translate, scale=self.scale, shear=self.shear,
            brightness_jitter=self.brightness, contrast_jitter=self.contrast,
            label_attributes=('label', 'gaze') if gaze else None,
        ) if train else {}
        num_workers = 0 if platform.system().lower() == 'windows' else self.num_workers
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            image_size=self.size,
            shuffle=train,
            num_workers=num_workers,
            **train_args
        )

    # Helper for the simple runner
    def args(self):
        return {k: v for k, v in self.items() if not k.startswith('_')}


# --- The rest of the original script's helper classes for CLI/GUI are here ---
# --- We don't need to touch them because we are bypassing them in the runner below ---
class _AutoArg:
    def __init__(self, default, help, *flags, **kwargs): self.default, self.help, self.flags = default, help, flags


class PathArg(_AutoArg): pass


class BoolArg(_AutoArg): pass


class ChoiceArg(_AutoArg):
    def __init__(self, default, choices, *args, **kwargs): super().__init__(default, *args,
                                                                            **kwargs); self.choices = choices


class NumberArg(_AutoArg):
    def __init__(self, default, range, *args, **kwargs): super().__init__(default, *args, **kwargs); self.range = range


# --- MODIFIED: Simple runner block instead of CLI/GUI ---
if __name__ == '__main__':
    print("--- Preparing to run with hard-coded settings ---")
    ROOT = Path(__file__).absolute().parent
    train_dir = ROOT / 'sbvpi/ucenje/train'
    val_dir = ROOT / 'sbvpi/ucenje/val'
    model_path = ROOT / 'squeezenet.py'
    save_dir = ROOT / 'exts'

    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found at: {train_dir}")
    num_classes = len([d for d in os.listdir(train_dir) if os.path.isdir(train_dir / d)])
    print(f"Detected {num_classes} classes from '{train_dir}'")

    main = Main()

    main.model_path = model_path
    main.train_dir = train_dir
    main.val_dir = val_dir
    main.save_dir = save_dir

    main.num_classes = num_classes
    main.lr = 5e-5
    main.epochs = 60
    main.batch_size = 16
    main.num_workers = 12
    main.size = 400
    main.alpha =0.95  # Enable gaze loss component
    main.early_stopping = 20
    main.optimiser = 'Adam'
    main.resume = False

    # Print the final configuration for confirmation
    print("--- Using the following configuration ---")
    config_to_print = ['model_path', 'train_dir', 'val_dir', 'save_dir', 'lr', 'epochs', 'num_classes', 'batch_size',
                       'size', 'alpha', 'optimiser']
    for key in config_to_print:
        print(f"{key}: {main[key]}")
    print("-----------------------------------------")

    # 5. Run the training process
    main()