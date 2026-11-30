"""Seg + Det tests. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch
from deepforge.models.segmentation import UNet, DeepLabV3, FCN
from deepforge.models.detection import YOLO, SSD, FasterRCNN
def test_unet(): assert UNet(3,21).eval()(torch.randn(1,3,64,64)).shape==(1,21,64,64)
def test_deeplab(): assert DeepLabV3(21).eval()(torch.randn(1,3,64,64)).shape[1]==21
def test_fcn(): assert FCN(21).eval()(torch.randn(1,3,64,64)).shape[1]==21
def test_yolo(): assert YOLO(20).eval()(torch.randn(1,3,64,64)).shape[-1]==25
def test_ssd():
    loc, conf = SSD(21).eval()(torch.randn(1,3,64,64)); assert loc.shape[0]==1 and conf.shape[0]==1
def test_fasterrcnn():
    box, cls, rpn = FasterRCNN(21).eval()(torch.randn(1,3,64,64)); assert cls.shape[0]==1
