"""Transformer tests. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch
from deepforge.models.transformer import vit_small, swin_tiny, BertClassifier, GPT
def test_vit(): assert vit_small(10).eval()(torch.randn(1,3,224,224)).shape==(1,10)
def test_swin(): assert swin_tiny(10).eval()(torch.randn(1,3,64,64)).shape==(1,10)
def test_bert(): assert BertClassifier(num_classes=2).eval()(torch.randint(0,1000,(1,16))).shape==(1,2)
def test_gpt():
    logits,_ = GPT(vocab_size=100, block_size=16, n_layer=2, n_head=4, n_embd=64).eval()(torch.randint(0,100,(1,8)))
    assert logits.shape==(1,8,100)
