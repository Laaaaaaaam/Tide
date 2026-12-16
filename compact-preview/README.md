# Tide Compact Preview 0.1.7

**A derivative of Strata, not the independent Tide Core.** This preview applies a direct AVX2 decode-and-compute path to the Compact quantized CPU kernels, without reducing expert count or changing the intended quantization. It also contains the original preview's optional experimental SSD dispatch path; the standalone command leaves that path off. This source release is intended for Windows x64, AVX2, NVIDIA Ada `sm_89`, CUDA 13. [[upstream commit](https://github.com/Niko1221/Strata/tree/bda5304696718c4a7b19e081e5a43fb08d1f97ae)] [[upstream MIT license](STRATA-LICENSE.txt)]

## Build

Install Python 3.12+, Microsoft Visual Studio 2022 C++ Build Tools, CMake, Ninja, and [CUDA 13](https://developer.nvidia.com/cuda-downloads). Make CMake/Ninja available on PATH; set `VCVARS64` if Visual Studio is in a different directory. In a Windows Command Prompt from this directory:

```bat
curl.exe -fL https://codeload.github.com/Niko1221/Strata/tar.gz/bda530469671 -o strata-upstream.tar.gz
python -B tools\bootstrap.py --archive strata-upstream.tar.gz
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
build.cmd
out\win64\strata.exe --version
python -B serve_compact.py --help
```

`bootstrap.py` verifies the exact upstream archive SHA-256 (`06cba6362565b6f7c181947b0256ecdb4baaf4107a9d2b1d048b9907eff22b23`), checks pre-patch file hashes and refuses to overwrite an existing build directory. `build.cmd` builds the preview and runs CPU numerical parity checks against the pinned base kernels. The native binary is `out/win64/strata.exe`; the name is intentional. Do not replace Strata's installed engine with this preview.

## Serve your verified local Compact model

1. Obtain [the six Compact v3 files from the pinned Strata model revision](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/tree/7075570aadec5c33168c9295521d032bc2b83c48), or the [publisher's ModelScope mirror](https://modelscope.cn/models/strata-engine/Qwen4-35B-A3B-Strata/files). Keep the main `Qwen4-35B-A3B-Compact-v3.strata`, `Qwen4-35B-A3B-PLE-Q4.gguf` and the four files in `tokenizer/` in their original layout. The helper verifies publisher sizes and SHA-256 before preparing anything. Allow about 33 GiB of working disk space beyond operating-system headroom; use an SSD.
2. From [official Strata release v0.2.30](https://github.com/Niko1221/Strata/releases/tag/v0.2.30), download and unzip `strata-control-0.1.79-windows-x86_64.zip` (63,715,634 bytes; SHA-256 `4030f65db047f78a5eb07c308122b5744243692dd8a9a1df17ef3735d90ea4a5`). Get CUDA 13 cuBLAS from NVIDIA, not this source release. Have both `cublas64_13.dll` and `cublasLt64_13.dll` in your chosen CUDA runtime directory.
3. Use Control's included Python (it includes zstandard) to run Tide's standalone launcher. Substitute your own paths; weights and generated cache directories must be separate. Keep the printed API key private.

```bat
CONTROL_DIR\python\python.exe -B serve_compact.py --control CONTROL_DIR --weights MODEL_DIR --prepared PREPARED_DIR --cuda-bin CUDA_BIN_DIR
```

The local API binds to `http://127.0.0.1:48746/v1`; select `tide-compact` and send a Bearer API key. The default context limit is 32,768, configurable up to 262,144; a workload that actually fills 256K was not verified.

Prior testing on an RTX 4070 SUPER included Compact v3 deployment and a real reply in Sunday using the preview engine. It does not establish an equivalent runtime on other GPUs or a full 256K test. The separate standalone launcher is not Sunday's downloader or installer.

See [LICENSING.md](../LICENSING.md) for redistribution boundaries.
