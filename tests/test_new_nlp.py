"""New NLP tests. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch
from deepforge.models.nlp.ner import NER
from deepforge.models.nlp.qa import QA
from deepforge.models.nlp.summarizer import Summarizer
from deepforge.models.nlp.translator import Translator
def test_ner(): assert NER(vocab=1000).eval()(torch.randint(0,1000,(1,16))).shape==(1,16,9)
def test_qa():
    s,e = QA(vocab=1000).eval()(torch.randint(0,1000,(1,16))); assert s.shape==(1,16)
def test_summarizer(): assert Summarizer(vocab=1000).eval()(torch.randint(0,1000,(1,16))).shape==(1,16)
def test_translator(): assert Translator(1000,1000).eval()(torch.randint(0,1000,(1,8)), torch.randint(0,1000,(1,8))).shape==(1,8,1000)
