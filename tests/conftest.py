"""Configure the same loopback session before any test imports liblsl."""
import os
from pathlib import Path

os.environ["LSLAPICFG"] = str(Path(__file__).with_name("lsl_local.cfg"))
