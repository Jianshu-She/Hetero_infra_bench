"""pytest plugin used by run_tests.sh (loaded with `-p force_cpu_platform`).

vLLM picks its platform from what is installed on the machine: a CUDA build on
a machine with NVIDIA GPUs always resolves to the CUDA platform, even when
CUDA_VISIBLE_DEVICES is empty. The target environment of this task is the CPU
backend, so when VLLM_TEST_FORCE_CPU_PLATFORM=1 this plugin installs vLLM's
own CpuPlatform object as the current platform before any test module is
imported. Nothing else is patched.
"""
import os

if os.environ.get("VLLM_TEST_FORCE_CPU_PLATFORM") == "1":
    import vllm.platforms as _platforms
    from vllm.platforms.cpu import CpuPlatform

    _platforms._current_platform = CpuPlatform()
