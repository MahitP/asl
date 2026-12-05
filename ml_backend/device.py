"""
Pick the best available compute device for training and inference.

Order: Apple Silicon (MPS) -> CUDA / AMD ROCm -> AMD/Intel on Windows (DirectML) -> CPU.

- AMD GPUs on Linux/WSL with a ROCm build of PyTorch report themselves as "cuda",
  so they are covered by the CUDA check.
- AMD GPUs on Windows use DirectML via the optional `torch-directml` package.
- Set ASL_DEVICE=cpu|mps|cuda|directml to force a device.
"""

from __future__ import annotations

import os

import torch


def _directml_device():
    try:
        import torch_directml  # type: ignore

        if torch_directml.is_available():
            return torch_directml.device()
    except Exception:
        pass
    return None


def select_device(verbose: bool = True):
    forced = os.environ.get("ASL_DEVICE", "").strip().lower()
    dev = None
    name = "cpu"
    if forced == "cpu":
        dev = torch.device("cpu")
    elif forced == "directml":
        dev, name = _directml_device(), "directml (AMD/Intel GPU on Windows)"
    elif forced in ("mps", "cuda"):
        dev, name = torch.device(forced), forced

    if dev is None and not forced:
        if torch.backends.mps.is_available():
            dev, name = torch.device("mps"), "mps (Apple Silicon)"
        elif torch.cuda.is_available():
            is_rocm = getattr(torch.version, "hip", None) is not None
            dev = torch.device("cuda")
            name = f"cuda ({'AMD ROCm' if is_rocm else 'NVIDIA'}: {torch.cuda.get_device_name(0)})"
        else:
            dml = _directml_device()
            if dml is not None:
                dev, name = dml, "directml (AMD/Intel GPU on Windows)"

    if dev is None:
        dev, name = torch.device("cpu"), "cpu"
    if verbose:
        print(f"[device] using {name}")
    return dev


def device_type(dev) -> str:
    """'mps' | 'cuda' | 'privateuseone' (DirectML) | 'cpu' — handy for feature checks."""
    return getattr(dev, "type", str(dev))


def cpu_state_dict(module) -> dict:
    """state_dict copied to CPU so checkpoints save/load the same on every device."""
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}
