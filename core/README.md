# Tide Core 0.2.11

Independent Qwen4-35B-A3B UD-IQ4_XS engine: GGUF reading, Qwen4 inference, CPU/GPU expert routing, GPU-resident expert scheduling, paged KV state and optional speculative decoding. This is **not** the Strata-derived Compact runtime and does not support Compact, generic GGUFs, or model training.

## Build on Windows x64 (NVIDIA)

Install Python 3.12+ and Visual Studio 2022 Build Tools with the C++ workload. Install [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (CUDA 13 used in the Windows validation). From this directory in Command Prompt:

```bat
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
build.cmd
python -B cpu_suite.py
python -B chat.py --help
python -B service.py --help
```

Set `VCVARS64` if Visual Studio is in a nondefault location. The build emits `out/tide.dll`. Default architecture: NVIDIA Ada `sm_89`; override with `TIDE_ARCH` for experimental use. The separately supplied `build-hip.cmd` is experimental and needs the AMD HIP SDK; AMD inference and Linux are not qualified here. Core’s Python CLI/API has no PyTorch dependency.

## Local models, then run

Use the two exact local inputs from the [pinned Unsloth Qwen4 GGUF revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c):

- `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (SHA-256 `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c`).
- `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` (the separate PLE input, SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`), saved as `ple.gguf` in your chosen model directory.

The validated run used a trunk extracted from the first file by [Strata's v0.2.29 offline GGUF preparation tool](https://github.com/Niko1221/Strata/blob/v0.2.29/terminal/tools/qwen4_split_gguf.py), which is a separate preparation tool, not a Tide Core runtime dependency. Use the publisher's tool and dependencies (NumPy and GGUF), not a second copy of this model. Leave MTP off unless you have separately prepared and verified a supported draft. Do not merge or requantize the two inputs just to make the filenames match.

```bat
python PATH_TO_STRATA_TOOLS\qwen4_split_gguf.py --gguf PATH_TO_FIRST_FILE --out MODEL_DIR\trunk40-UD-IQ4_XS.gguf
python -B chat.py --weights MODEL_DIR --ctx 2048 --limit 64 --prompt "Why does the Moon shine?"
python -B service.py --weights MODEL_DIR --ctx 2048 --port 48745
```

The extracted trunk in the validated run had SHA-256 `2d1d1cd54a2020ada6740f8b629ab2a82348f710751d67750ba477958e6fe7f7`. The service only listens on `127.0.0.1`; use the session key printed at startup (or pass `TIDE_API_KEY` in the environment) as a Bearer token. It returns tool proposals; it does not execute local tools. Do not publish the key or logs.

A prior matched test on RTX 4070 SUPER used FP16 KV, 2K configured context, 93 input / 96 generated tokens without a draft. With resident-first on, Tide was 48.27 tok/s vs Strata 0.1.77 at 46.67 tok/s in that particular hot run; without resident-first Tide was 42.70 tok/s. That is not an across-model speed claim. The model-free smoke suite exercises the local API protocol, function proposals, session logic and parsing with synthetic data.
