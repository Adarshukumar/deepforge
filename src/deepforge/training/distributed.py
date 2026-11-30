"""Distributed training (DDP). Owner: Adarsh Kumar."""
import torch, torch.distributed as dist
def setup_distributed(backend="nccl"):
    if not dist.is_initialized(): dist.init_process_group(backend)
def get_rank(): return dist.get_rank() if dist.is_initialized() else 0
def is_main(): return get_rank() == 0
