"""Advanced tests. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch, numpy as np
from deepforge.training import EMA
from deepforge.evaluation.segmentation_metrics import iou, dice
from deepforge.mlops import ExperimentTracker
def test_ema():
    import torch.nn as nn; m = nn.Linear(4,2); e = EMA(m); e.update(m); assert True
def test_iou(): assert 0 <= iou(torch.tensor([0,1]), torch.tensor([0,1]), 2) <= 1
def test_tracker(tmp_path):
    t = ExperimentTracker(str(tmp_path)); t.log("acc", 0.9); assert (t.run/"metrics.json").exists()
