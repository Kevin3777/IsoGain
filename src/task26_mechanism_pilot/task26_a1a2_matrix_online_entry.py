#!/usr/bin/env python3
"""Entry point for the frozen Task26 matrix worker with R4.5 tiled projection."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import task26_a1a2_matrix_v1 as worker
import task26_r45_main_projection as fused

worker.save_metrics_for_questions = fused.save_metrics_for_questions
worker.SOURCE_VERSION = fused.SOURCE_VERSION

if __name__ == "__main__":
    worker.main()
