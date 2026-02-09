"""
Auxiliary module with various utility constants.

- `IMG_EXTS` is a tuple of valid image extensions.
- `ROOT` is the root directory of the project.
- `EYEZ` is the location of the EyeZ directory, where all the data, models, and results are saved.
"""

from collections import defaultdict
from functools import partial
import getpass
from pathlib import Path
import platform
import os
import re
import socket


IMG_EXTS = '.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tif', '.tiff', '.ppm'


# ROOT is the root directory of the project
ROOT = Path(__file__).absolute().parent.parent


# EYEZ is the location of the EyeZ directory, where all the data and results are stored
# Check the following locations on UNIX/Windows systems:
_UNIX = defaultdict(lambda: ('/hdd', f'/media/{getpass.getuser()}/All Your Base'))
_WINDOWS = defaultdict(lambda: ('C:/', 'D:/', 'E:/', 'F:/', 'G:/', 'H:/'))
# Both are dictionaries of lists: keys are the specific computer names and the lists are the (ordered) locations to check for EyeZ directory
# e.g. _WINDOWS['Funny-Computer-Name'] = 'F:/', 'G:/', 'D:/Documents', 'E:/'
def _find_eyez():
	if 'EYEZ' in os.environ:
		return Path(os.environ['EYEZ'])
	pc_name = socket.gethostname()
	if platform.system().lower() == 'windows':  # We're on Windows
		locations = _WINDOWS[pc_name]
	elif 'microsoft' in platform.uname().release:  # We're on WSL
		regex = re.compile(r'([a-zA-Z]):')  # Match C:, D:, E:, etc.
		wslify = partial(regex.sub, lambda x: f'/mnt/{x[0][0].lower()}')  # E.g. C:/Users --> /mnt/c/Users
		locations = map(wslify, _WINDOWS[pc_name])
	else:  # We're on Unix proper
		locations = _UNIX[pc_name]
	for path in locations:
		print(path)
		eyez = Path(path)/'EyeZ'
		if eyez.is_dir():
			return eyez
EYEZ = "../../EyeZ"