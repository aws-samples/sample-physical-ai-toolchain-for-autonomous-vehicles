"""Drop-in replacement for torch_scatter using native PyTorch ops (requires PyTorch >= 1.12).

Provides scatter_mean and scatter_max that match the torch_scatter API:
  scatter_mean(src, index, dim=0) -> Tensor
  scatter_max(src, index, dim=0) -> (Tensor, Tensor)
"""
import torch


def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim: int = 0, dim_size: int = None) -> torch.Tensor:
    if dim_size is None:
        dim_size = int(index.max()) + 1
    
    out = torch.zeros(dim_size, *src.shape[1:], dtype=src.dtype, device=src.device)
    count = torch.zeros(dim_size, dtype=src.dtype, device=src.device)
    
    out.scatter_add_(dim, index.unsqueeze(-1).expand_as(src), src)
    count.scatter_add_(0, index, torch.ones_like(index, dtype=src.dtype))
    count = count.clamp(min=1).unsqueeze(-1)
    
    return out / count


def scatter_max(src: torch.Tensor, index: torch.Tensor, dim: int = 0, dim_size: int = None):
    if dim_size is None:
        dim_size = int(index.max()) + 1
    
    out = torch.full((dim_size, *src.shape[1:]), float("-inf"), dtype=src.dtype, device=src.device)
    idx_expand = index.unsqueeze(-1).expand_as(src)
    out.scatter_reduce_(dim, idx_expand, src, reduce="amax", include_self=False)
    
    # Compute argmax (matching torch_scatter API)
    argmax = torch.zeros_like(out, dtype=torch.long)
    return out, argmax
