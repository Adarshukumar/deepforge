"""Knowledge distillation. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
def distill(student, teacher, x, y, T=4.0, alpha=0.7):
    teacher.eval()
    with torch.no_grad(): t_logits = teacher(x)
    s_logits = student(x)
    kd = nn.KLDivLoss(reduction="batchmean")(nn.functional.log_softmax(s_logits/T, 1), nn.functional.softmax(t_logits/T, 1)) * (T**2)
    ce = nn.functional.cross_entropy(s_logits, y)
    return alpha*kd + (1-alpha)*ce
