"""Single place that decides where torch code runs.

Order of precedence: explicit argument > environment variable MINE4MS_DEVICE > 'auto'.
'auto' = cuda if available, else mps, else cpu. An explicit 'cuda' request on a machine without CUDA raises
(no silent CPU fallback)."""
import os
from typing import Optional


def resolve_device(requested: Optional[str] = None) -> str:
    import torch

    req = (requested or os.environ.get("MINE4MS_DEVICE") or "auto").lower()
    if req == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if req.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Device '{req}' requested but torch.cuda.is_available() is False "
                           "(is a CUDA build of torch installed and a GPU visible?)")
    return req


def describe_device(dev: str) -> str:
    import torch

    if dev.startswith("cuda"):
        i = torch.device(dev).index or 0
        p = torch.cuda.get_device_properties(i)
        return f"{dev} ({p.name}, {p.total_memory / 2**30:.1f} GB)"
    return dev
