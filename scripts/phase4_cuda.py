#!/usr/bin/env python3
"""Optional, real GPU stage timing for Phase 4.

Requires torch built with CUDA, NVIDIA driver, and real working GPU.
All measurements use torch.cuda.Event and explicit synchronize(),
including distinct H2D/kernel/D2H stages. No CPU fallback is permitted.
A/B compare only ordinary GPU add-vs-multiply probes; this is NOT
a new scientific kernel, a DINOv2 CUDA forward, or a speedup claim.
"""
from __future__ import annotations

import hashlib
import importlib
import math
import shutil
import subprocess
import time
from typing import Callable

from phase2_orca import HarnessContractError, require
from phase4_benchmark import Profile, Sample, _rss_peak_bytes


def preflight_gpu():
    require(shutil.which("nvidia-smi") is not None,
            "NVIDIA driver missing: nvidia-smi is required")
    result=subprocess.run(["nvidia-smi","-L"],capture_output=True,text=True,
                          timeout=15,check=False)
    require(result.returncode==0 and "GPU " in result.stdout,
            "no functional NVIDIA driver or visible GPU")
    try:
        torch=importlib.import_module("torch")
    except ModuleNotFoundError as exc:
        raise HarnessContractError(
            "GPU profile needs a CUDA-enabled PyTorch installation; no fallback") from exc
    require(torch.version.cuda is not None,
            "installed PyTorch is CPU-only, CUDA events unavailable")
    require(torch.cuda.is_available() and torch.cuda.device_count() >= 1,
            "CUDA device unavailable; aborting instead of benchmarking CPU")
    try:
        torch.cuda.set_device(0)
        tensor=torch.ones((8,),device="cuda:0",dtype=torch.float32)
        require(float(tensor.sum().item())==8.0, "CUDA smoke failed")
        torch.cuda.synchronize(0)
    except RuntimeError as exc:
        raise HarnessContractError(f"GPU initialization failed: {exc}") from exc
    return torch


def gpu_metadata(torch) -> dict:
    cap=torch.cuda.get_device_capability(0)
    return {
        "driver_probe":"nvidia-smi -L succeeded",
        "device_name":torch.cuda.get_device_name(0),
        "device_index":0,
        "compute_capability":list(cap),
        "torch_version":torch.__version__,
        "cuda_runtime_version":torch.version.cuda,
        "actual_device":"cuda",
        "cuda_events_measured":True,
        "full_dinov2_cuda_forward":False,
    }


def cuda_factory(profile: Profile) -> Callable[[str], Sample]:
    require(profile.backend=="cuda"
            and profile.gpu_sync_required and profile.include_transfers,
            "wrong GPU profile: real CUDA events and transfers required")
    torch=preflight_gpu()
    n=profile.batch*profile.tokens*profile.tile_size
    require(n>0 and n<=16_000_000,"unsafe CUDA smoke allocation")
    try:
        host=torch.empty((n,),dtype=torch.float32,pin_memory=True)
        host.copy_(torch.arange(n,dtype=torch.float32).remainder(31) / 31.0)
        device_data=torch.empty_like(host,device="cuda:0")
        device_output=torch.empty_like(host,device="cuda:0")
        host_output=torch.empty((n,),dtype=torch.float32,pin_memory=True)
    except (RuntimeError,torch.cuda.OutOfMemoryError) as exc:
        raise HarnessContractError(f"GPU allocation failure/OOM: {exc}") from exc

    def execute(variant: str) -> Sample:
        require(variant in ("A","B"),"unknown GPU variant")
        require(torch.cuda.is_available(),"GPU disappeared; refusing fallback")
        # Preserve the whole wall clock, but use CUDA events for each
        # device stage, synchronizing before and after the entire sample.
        try:
            torch.cuda.synchronize(0)
            torch.cuda.reset_peak_memory_stats(0)
            wall_start=time.perf_counter_ns()
            begin_transfer=torch.cuda.Event(enable_timing=True)
            end_transfer=torch.cuda.Event(enable_timing=True)
            begin_kernel=torch.cuda.Event(enable_timing=True)
            end_kernel=torch.cuda.Event(enable_timing=True)
            begin_receive=torch.cuda.Event(enable_timing=True)
            end_receive=torch.cuda.Event(enable_timing=True)
            with torch.no_grad():
                begin_transfer.record()
                device_data.copy_(host,non_blocking=True)
                end_transfer.record()
                begin_kernel.record()
                if variant=="A":
                    torch.add(device_data,device_data,out=device_output)
                else:
                    torch.mul(device_data,2.0,out=device_output)
                end_kernel.record()
                begin_receive.record()
                host_output.copy_(device_output,non_blocking=True)
                end_receive.record()
            torch.cuda.synchronize(0)
            duration=(time.perf_counter_ns()-wall_start)/1e6
            h2d=begin_transfer.elapsed_time(end_transfer)
            kernel=begin_kernel.elapsed_time(end_kernel)
            d2h=begin_receive.elapsed_time(end_receive)
            peak=int(torch.cuda.max_memory_allocated(0))
            reserved=int(torch.cuda.max_memory_reserved(0))
            # Copy is COMPLETE after synchronize; fingerprint preserves
            # the same numerical output across A and B without model data.
            fingerprint=hashlib.sha256(host_output.numpy().tobytes()).hexdigest()
        except (RuntimeError,torch.cuda.OutOfMemoryError) as exc:
            raise HarnessContractError(f"CUDA event/probe failed/OOM: {exc}") from exc
        require(all(math.isfinite(x) and x>0 for x in (duration,h2d,kernel,d2h)),
                "GPU event produced invalid/missing stage timings")
        return Sample(
            variant=variant,backend="cuda",
            requested_device="cuda",actual_device="cuda",
            timing_source="cuda_events",synchronized=True,
            gpu_events_verified=True,
            end_to_end_ms=duration,kernel_ms=kernel,
            h2d_ms=h2d,d2h_ms=d2h,
            process_rss_peak_bytes=_rss_peak_bytes(),
            python_traced_peak_bytes=None,
            gpu_peak_allocated_bytes=peak,gpu_peak_reserved_bytes=reserved,
            output_digest=fingerprint)
    execute.gpu_metadata=gpu_metadata(torch)
    return execute
