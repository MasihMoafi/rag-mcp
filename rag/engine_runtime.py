"""Startup identity and defaults shared by the engine and its clients."""
import hashlib
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TQDM_DISABLE", "1")

SERVER_SOURCE_SHA256 = hashlib.sha256(Path(__file__).with_name("server.py").read_bytes()).hexdigest()
