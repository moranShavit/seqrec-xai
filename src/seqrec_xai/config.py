"""Central config — edit CHECKPOINT_DIR to point at your trained model."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

SEQREC_ROOT = Path("/home/mshav/projects/seqrec")

@dataclass
class XAIConfig:
    # --- paths ---
    # Directory containing best/ or final/ checkpoint from seqrec training.
    checkpoint_dir: Path = SEQREC_ROOT / "outputs" / "best" / "seqrec_best_so_far"

    # Where seqrec downloads Amazon raw data.
    data_root: Path = SEQREC_ROOT / "raw_data"

    # Where this project saves extracted embeddings and metadata.
    output_dir: Path = Path(__file__).parents[2] / "embeddings"

    # --- data settings (must match the training run) ---
    dataset_name: str = "Beauty"
    max_title_words: int = 20
    include_category: bool = False   # best model: no_item_category=true
    rating_score: float = 1.0
    min_user_seq_len: int = 3

    # --- encoding ---
    batch_size: int = 256

    def __post_init__(self):
        # Allow override via env vars so you don't have to edit this file.
        if cp := os.environ.get("SEQREC_CHECKPOINT"):
            self.checkpoint_dir = Path(cp)
        if dr := os.environ.get("SEQREC_DATA_ROOT"):
            self.data_root = Path(dr)
        self.output_dir.mkdir(parents=True, exist_ok=True)
