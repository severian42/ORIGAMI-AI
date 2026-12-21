"""Opt-in paired training trials for local SmolLM2 checkpoints."""

from .data import prepare
from .train import train
from .evaluate import compile_run, evaluate, predict
from .live import replay

from .panel import prepare_panel
from .convergence import train_panel
from .trial import compile_panel, hidden_panel, score_panel
from .science import prepare_science, run_science
from .transfer import run_transfer
from .steer import steer_panel
from .deploy import export_receiver, PanelSession
from .report import summary, dashboard, verify_archive
from .validation import verify_results
from .frozen import compile_frozen
