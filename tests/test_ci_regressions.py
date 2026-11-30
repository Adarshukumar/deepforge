"""Regression tests for model and forecasting failures caught by CI."""
import numpy as np
import torch

from deepforge.models.cnn.efficientnet import MBConv
from deepforge.models.cnn.shufflenet import ShuffleBlock
from deepforge.models.detection.faster_rcnn import FasterRCNN
from deepforge.models.timeseries.arima import ARIMA


def test_mbconv_expansion_and_downsampling_backpropagate():
    block = MBConv(8, 16, stride=2, expand_ratio=6).eval()
    x = torch.randn(2, 8, 16, 16, requires_grad=True)
    out = block(x)
    assert out.shape == (2, 16, 8, 8)
    out.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_shuffle_block_preserves_shape_and_gradients():
    block = ShuffleBlock(24, 116, stride=2).eval()
    x = torch.randn(2, 24, 8, 8, requires_grad=True)
    out = block(x)
    assert out.shape == (2, 116, 4, 4)
    out.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_arima_learns_linear_sequence():
    history = np.arange(20, dtype=float)
    model = ARIMA(p=3).fit(history)
    np.testing.assert_allclose(
        model.predict(history, 3), [20, 21, 22], atol=1e-8
    )


def test_faster_rcnn_rpn_contains_box_and_objectness_outputs():
    model = FasterRCNN(5).eval()
    with torch.no_grad():
        boxes, classes, rpn = model(torch.randn(2, 3, 64, 64))
    assert boxes.shape == (2, 20)
    assert classes.shape == (2, 5)
    assert rpn.shape == (2, 54, 8, 8)
