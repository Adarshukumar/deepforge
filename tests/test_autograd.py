"""Autograd tests. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from deepforge.autograd import Value, MLP, Adam
def test_add_mul():
    a,b = Value(2.0), Value(3.0); c = a*b+a; c.backward()
    assert abs(c.data-8.0)<1e-6 and abs(a.grad-4.0)<1e-6 and abs(b.grad-2.0)<1e-6
def test_xor():
    X=[[0.,0.],[0.,1.],[1.,0.],[1.,1.]]; y=[0.,1.,1.,0.]
    m=MLP([2,8,1]); o=Adam(m.parameters(), lr=0.05)
    for _ in range(60):
        preds=[m(x)[0] for x in X]; loss=sum((p-t)**2 for p,t in zip(preds,y))*0.25
        o.zero_grad(); loss.backward(); o.step()
    assert loss.data < 0.25
