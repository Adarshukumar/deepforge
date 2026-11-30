"""Example 01 — XOR from scratch. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from deepforge.autograd import MLP, Adam
X=[[0.,0.],[0.,1.],[1.,0.],[1.,1.]]; y=[0.,1.,1.,0.]
model=MLP([2,16,16,1]); opt=Adam(model.parameters(), lr=0.05)
for step in range(1,101):
    preds=[model(x)[0] for x in X]; loss=sum((p-t)**2 for p,t in zip(preds,y))*0.25
    opt.zero_grad(); loss.backward(); opt.step()
    if step%20==0: print(f"step {step} loss={loss.data:.4f} preds={[round(p.data,2) for p in preds]}")
print("XOR learned from scratch!")
