"""Detection models. Owner: Adarsh Kumar."""
from .yolo import YOLO
from .ssd import SSD
from .faster_rcnn import FasterRCNN
__all__ = ["YOLO","SSD","FasterRCNN"]
