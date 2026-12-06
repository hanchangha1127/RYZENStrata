# Set up RYZENStrata

Use a Ryzen AI Max+ 395 or 495 system with 64 GiB or more installed. A 48 GiB or larger graphics memory allocation is recommended. Keep the model data on an SSD connected to the machine that runs Strata.

## Qwen4-35B-A3B on Windows x64

### OrcaRouter abliterated Mix-33G

Obtain `Qwen4-35B-A3B-abliterated-Mix-33G.gguf` from the gated model repository and put it on a local SSD. Install the AMD graphics driver and 64-bit Python 3.10 or later. From the RYZENStrata checkout, use the directory containing your GGUF in both commands. [Model publisher](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF)

```powershell
py -3 tools/agent_setup.py --model qwen4-35b-a3b-abliterated-mix-33g --data-dir 'D:\Models\Qwen4-abliterated' --plan
py -3 tools/agent_setup.py --model qwen4-35b-a3b-abliterated-mix-33g --data-dir 'D:\Models\Qwen4-abliterated'
```

The profile runs one request at a time at 1,048,576 context tokens with Q8 KV, fused GPU attention and direct SSD reads of the N-gram table. The only drafter is the GGUF's own MTP layer. The default API model ID is `qwen4-35b-a3b-abliterated-mix-33g`. [Mix-33G setup and verification](../profiles/qwen4-abliterated/README.md)

### Unsloth UD-Q4_K_M with DMTP

On Windows, use `py -3 tools/agent_setup.py --model qwen4-35b-a3b --drafting dmtp --data-dir 'D:\Models\qwen4'` with your SSD folder. The native GPU target and its embedded MTP run with a second ROCm process that proposes the continuation. [DMTP setup, requirements and limits](../profiles/qwen4-35b/dmtp/README.md)

### Unsloth UD-Q4_K_M with embedded MTP

Use `py -3 tools/agent_setup.py --model qwen4-35b-a3b --drafting mtp --data-dir 'D:\Models\qwen4'` on Windows with your SSD folder. The target and embedded MTP use the same original Unsloth GGUFs. Setup reuses an existing MTP selection for that model directory. [Embedded MTP setup](../profiles/qwen4-35b/mtp/README.md)

### Unsloth UD-Q4_K_M with DFlash2

Install the AMD graphics driver and 64-bit Python 3.10 or later. From the repository root, preview the Qwen4 installation and then run it.

```powershell
py -3 tools/agent_setup.py --model qwen4-35b-a3b --plan
py -3 tools/agent_setup.py --model qwen4-35b-a3b
```

If you already have the GGUFs, add `--data-dir "D:\Models\Qwen4"` to both commands, using the SSD folder that contains your files. Setup reuses matching files and downloads missing ones. The two Unsloth UD-Q4_K_M shards and the Magnitude DFlash2 BF16 drafter total 35.97 GB. Allow additional space for the Windows HIP package and prepared assets.

Qwen4 serves one request at a time with a native 1,048,576-token context window. Use `--context 262144` for 256K or `--context 1048576` for 1M. Setup starts the server in the background and checks a chat completion at `http://127.0.0.1:8080/v1`. If the matching server is already processing a request, setup verifies the loaded model, context and active status. The model directory contains `Start-Qwen4-Strata.bat` and `Stop-Qwen4-Strata.bat` for subsequent starts and stops. [Qwen4 profile and model filenames](../profiles/qwen4-35b/README.md)

## Qwen3.8-Flash-Next setup (default)

Clone `hanchangha1127/RYZENStrata` and run the command for your system from the repository root:

- Windows x64 uses `py -3 tools/agent_setup.py`. Install the AMD graphics driver and Python 3.10 or later. Setup reuses a compatible fork build or downloads the pinned Windows HIP engine with per-request DFlash2 vocabularies. The release path requires no compiler. [RYZENStrata release](https://github.com/hanchangha1127/RYZENStrata/releases/tag/ryzen-v0.3.0)
- Native x86-64 Linux uses `python3 tools/agent_setup.py`. Install Python 3.10 or later with `venv` support. The system needs the AMD `amdgpu` driver and permission to use the GPU. The upstream [Strix Halo guide](STRIX_HALO.md#1-the-toolchain-no-root-needed) documents the compiler and driver setup.

The Windows ZIP contains the executables and packaged ROCm runtime at the archive root and under `rocm/`. Setup resumes interrupted downloads, verifies the ZIP against the SHA-256 in the checkout, and caches the verified engine under `dist/windows-engine/`. The same directory is used for model preparation, launch, and later starts.

Windows source builds are available with `py -3 tools/agent_setup.py --build-engine`. Install Visual Studio Build Tools with the C++ workload first. The script installs the pinned CMake and Ninja if needed and stages a separate build under `dist/`. To use a compatible local Windows HIP engine, set `STRATA_RYZEN_ENGINE_DIR` to the directory that contains `strata.exe` and `BUILD.json`.

The script uses a local SSD for the model data. Append `--data-dir <directory>` if the default folder is on a different drive. It reuses verified model files on subsequent runs. A first run downloads about 67.6 GB for the Q2_0 and DFlash2 weights, plus engine build dependencies where needed. The SSD also needs room for the prepared model files.

Append `--plan` to check the machine, available engine, expected downloads, and SSD without installing anything. A normal run finishes by submitting a chat request to the loopback API. The default address is `http://127.0.0.1:8080/v1`. Set `--port` if port 8080 is already in use.

The launch defaults to 262,144 context tokens and Q8 KV. The engine uses direct reads for the N-gram table. A smaller context can be selected if the driver cannot allocate enough memory. On Windows, Windows-visible usable system memory excludes the dedicated GPU allocation, so check the amount installed for the 64 GiB threshold.

The [technical reference](AI_REFERENCE.md) lists the expected runtime settings and API endpoints.

## Set the number of concurrent Qwen3.8 requests

The default is one request. With DFlash2 enabled, choose `--parallel 2`, `4`, `8` or `16` at startup. Each slot gets the requested context length. The GPU shares the model weights and needs additional memory for each slot's KV cache, verification state and drafter buffers. Parallel mode keeps each active conversation's state on the GPU and disables optional host snapshots of earlier prompts. If the requested slots and all routed experts cannot fit, choose fewer slots or a shorter context.

For example, the following command starts two requests with an 8,192-token context per request on Windows:

```powershell
py -3 tools/agent_setup.py --parallel 2 --context 8192
```

For a prepared installation, use `python terminal/strata.py launch --parallel 2 --context 8k` with the installation's usual data directory and engine. In the desktop app, set **Concurrent requests** in the model settings, then reload the model. Start with `--parallel 1` to return to single-request serving.
