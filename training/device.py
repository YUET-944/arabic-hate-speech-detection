"""Clean device-selection and backend-specific memory management (CUDA / MPS / CPU)."""
from dataclasses import dataclass, asdict
import gc
import torch


@dataclass
class BackendInfo:
    requested: str
    backend: str
    device_name: str
    fp16: bool
    bf16: bool
    pin_memory: bool
    use_cpu: bool

    def to_dict(self) -> dict:
        return asdict(self)


def mps_available() -> bool:
    """Return True only when PyTorch MPS is built and runtime-available."""
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def select_device(requested: str = "auto", allow_mps: bool = True) -> BackendInfo:
    """Resolve execution backend deterministically without silent post-failure switching."""
    req = requested.lower()
    if req not in {"auto", "cuda", "mps", "cpu"}:
        raise ValueError(f"Invalid device='{requested}'. Choose from auto, cuda, mps, cpu.")

    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested device='cuda', but CUDA is not available.")
        return BackendInfo(
            requested=req,
            backend="cuda",
            device_name=torch.cuda.get_device_name(0),
            fp16=True,
            bf16=False,
            pin_memory=True,
            use_cpu=False,
        )

    if req == "mps":
        if not mps_available():
            raise RuntimeError("Requested device='mps', but PyTorch MPS is not available.")
        if not allow_mps:
            raise RuntimeError("MPS is disabled for this model by default due to verified OOM.")
        return BackendInfo(
            requested=req,
            backend="mps",
            device_name="Apple Metal (MPS)",
            fp16=False,
            bf16=False,
            pin_memory=False,
            use_cpu=False,
        )

    if req == "cpu":
        return BackendInfo(
            requested=req,
            backend="cpu",
            device_name="CPU",
            fp16=False,
            bf16=False,
            pin_memory=False,
            use_cpu=True,
        )

    # req == "auto"
    if torch.cuda.is_available():
        return select_device("cuda", allow_mps=allow_mps)
    if allow_mps and mps_available():
        return select_device("mps", allow_mps=True)
    return select_device("cpu", allow_mps=allow_mps)


def clear_backend_cache(backend: str) -> None:
    """Release cached memory only for the active GPU backend; no-op for CPU."""
    gc.collect()
    if backend == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif backend == "mps" and mps_available() and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def get_backend_memory_stats(backend: str) -> dict:
    """Safely query allocated memory metrics for the active backend."""
    if backend == "cuda" and torch.cuda.is_available():
        return {
            "allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2),
            "reserved_mb": round(torch.cuda.memory_reserved(0) / (1024 ** 2), 2),
        }
    if backend == "mps" and mps_available() and hasattr(torch, "mps"):
        stats = {}
        if hasattr(torch.mps, "current_allocated_memory"):
            stats["current_allocated_mb"] = round(torch.mps.current_allocated_memory() / (1024 ** 2), 2)
        if hasattr(torch.mps, "driver_allocated_memory"):
            stats["driver_allocated_mb"] = round(torch.mps.driver_allocated_memory() / (1024 ** 2), 2)
        return stats
    return {}
