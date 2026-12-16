"""GPU hardware inspection and memory profiling utilities."""

from __future__ import annotations

import importlib.metadata
import platform
import threading
import time
from dataclasses import dataclass
from typing import Any

try:
    import pynvml
except ImportError:  # pragma: no cover
    pynvml = None

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


@dataclass(frozen=True)
class GpuInfo:
    """Detected NVIDIA GPU properties."""

    name: str
    total_vram_mb: float
    compute_capability: str
    supports_fp8: bool


def get_gpu_info(device_index: int = 0) -> GpuInfo:
    """Return GPU name, total VRAM in MiB, SM capability, and native FP8 support."""
    if torch is not None and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device_index)
        cc = f"{props.major}.{props.minor}"
        supports_fp8 = (props.major > 8) or (props.major == 8 and props.minor >= 9)
        return GpuInfo(
            name=props.name,
            total_vram_mb=round(props.total_memory / (1024**2), 1),
            compute_capability=cc,
            supports_fp8=supports_fp8,
        )

    if pynvml is not None:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            supports_fp8 = (major > 8) or (major == 8 and minor >= 9)
            return GpuInfo(
                name=name,
                total_vram_mb=round(mem.total / (1024**2), 1),
                compute_capability=f"{major}.{minor}",
                supports_fp8=supports_fp8,
            )
        except Exception:
            pass

    return GpuInfo(
        name="CPU / Unknown GPU",
        total_vram_mb=0.0,
        compute_capability="0.0",
        supports_fp8=False,
    )


def get_nvml_used_mb(device_index: int = 0) -> float:
    """Query current GPU used memory in MiB via NVML."""
    if pynvml is None:
        return 0.0
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return round(info.used / (1024**2), 2)
    except Exception:
        return 0.0


class NvmlPeakMonitor:
    """Background sampler tracking peak NVML GPU memory during inference."""

    def __init__(self, device_index: int = 0, interval_s: float = 0.05) -> None:
        self._device_index = device_index
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_mb: float = 0.0
        self.baseline_mb: float = 0.0

    def __enter__(self) -> "NvmlPeakMonitor":
        self.baseline_mb = get_nvml_used_mb(self._device_index)
        self.peak_mb = self.baseline_mb
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self._device_index)
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        current = get_nvml_used_mb(self._device_index)
        if current > self.peak_mb:
            self.peak_mb = current

    def _poll(self) -> None:
        while not self._stop.is_set():
            used = get_nvml_used_mb(self._device_index)
            if used > self.peak_mb:
                self.peak_mb = used
            time.sleep(self._interval_s)


def get_torch_peak_vram_mb(device_index: int = 0) -> float:
    """Return peak PyTorch CUDA memory allocated in MiB."""
    if torch is None or not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated(device_index) / (1024**2), 2)


def get_environment_metadata(device_index: int = 0) -> dict[str, Any]:
    """Collect driver, CUDA, Python, and inference framework versions for reproducibility."""
    gpu = get_gpu_info(device_index)
    driver_version: str | None = None
    if pynvml is not None:
        try:
            pynvml.nvmlInit()
            drv = pynvml.nvmlSystemGetDriverVersion()
            driver_version = drv.decode("utf-8") if isinstance(drv, bytes) else str(drv)
        except Exception:
            driver_version = None

    cuda_version = getattr(getattr(torch, "version", None), "cuda", None) if torch is not None else None
    packages: dict[str, str] = {}
    for pkg in ("torch", "transformers", "vllm", "bitsandbytes", "tensorrt_llm", "datasets"):
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue

    return {
        "python_version": platform.python_version(),
        "gpu_name": gpu.name,
        "compute_capability": gpu.compute_capability,
        "total_vram_mb": gpu.total_vram_mb,
        "driver_version": driver_version,
        "cuda_version": cuda_version,
        "packages": packages,
    }
