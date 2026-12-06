# RYZENStrata

RYZENStrata is a GPU text inference fork of Strata for AMD Ryzen AI Max+ 395 and 495 systems. It serves Qwen3.8-Flash-Next GSQ-RCO Q2_0 by default. Windows also supports two Qwen4-35B-A3B profiles with native 1,048,576-token context. Unsloth UD-Q4_K_M supports BF16 DFlash2, embedded MTP and GPU DMTP. Select `--drafting dmtp` to combine embedded MTP with the Piggy12 continuation drafter. [DMTP setup](profiles/qwen4-35b/dmtp/README.md) OrcaRouter abliterated Mix-33G uses the MTP block in the user's GGUF. [Upstream Strata](https://github.com/Niko1221/Strata) · [Qwen4 UD-Q4_K_M](profiles/qwen4-35b/README.md) · [Qwen4 abliterated Mix-33G](profiles/qwen4-abliterated/README.md)

## Set up with an AI agent

Give this repository URL and the model name to an AI agent with shell access on the target PC. For OrcaRouter Mix-33G, also give it the local SSD folder containing the GGUF from the model publisher. Setup checks the PC and SSD, prepares the model and HIP engine, and checks the local API. [Agent setup instructions](AGENTS.md)

| Model | System | Command from this checkout |
| --- | --- | --- |
| Qwen4-35B-A3B abliterated Mix-33G | Windows x64 | `py -3 tools/agent_setup.py --model qwen4-35b-a3b-abliterated-mix-33g --data-dir 'D:\Models\Qwen4-abliterated'` |
| Qwen4-35B-A3B | Windows x64 | `py -3 tools/agent_setup.py --model qwen4-35b-a3b` |
| Qwen3.8-Flash-Next (default) | Windows x64 | `py -3 tools/agent_setup.py` |
| Qwen3.8-Flash-Next (default) | Native x86-64 Linux | `python3 tools/agent_setup.py` |

Append `--plan` to check the hardware, SSD, and planned downloads without installing anything. On Windows, setup can use the checksum-verified release engine without a compiler. The [setup guide](docs/AI_SETUP.md) lists prerequisites and shows how to use a different SSD.

## Qwen3.8 hardware and defaults

| Setting | RYZENStrata |
| --- | --- |
| Processor | Ryzen AI Max+ 395 or Ryzen AI Max+ PRO 495, including the PRO 395 |
| GPU | Integrated Radeon 8060S or 8065S, using HIP (`gfx1151`) |
| OS | Windows x64 or native x86-64 Linux |
| Installed memory | At least 64 GiB of shared system memory |
| Graphics memory | At least 48 GiB recommended |
| Context window | 262,144 tokens by default |
| Concurrent requests | 1 by default. Select 1, 2, 4, 8 or 16 with `--parallel`. Multiple slots require DFlash2 and enough GPU memory for each slot's context. |
| K and V cache | Q8 by default |
| Attention | Fused GPU attention on the native QSA path |
| Draft model | DFlash2 Q4_0 |
| Draft vocabulary | Automatically follows English, Korean, Japanese, Chinese or French user messages. Each profile includes English and code. |
| N-gram table | Direct SSD reads |
| Inference | GPU only |

The model publisher lists 37.6 GB of transformer weights and a 28.8 GB N-gram table. Keep the model on an SSD. The context window, drafter, engine scratch buffers, and operating system need additional memory. The CPU and GPU share one memory pool, so count that memory once. Actual maximum context depends on how much memory the engine and driver can allocate. [Model files and memory requirements](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF#memory-requirements)

The Windows release and the measured before-and-after results are available here. [Windows release](https://github.com/hanchangha1127/RYZENStrata/releases/tag/ryzen-v0.3.1) · [Ryzen AI Max+ 395 benchmark](docs/bench-results/2026-11-24-ryzen395-q2/README.md)

## Run from source

For Qwen3.8 on Windows, append `--build-engine` to build the HIP engine from this checkout. Linux setup builds the Qwen3.8 engine locally. The Qwen4 profile includes separate rebuild instructions for its Windows HIP engine. [Setup guide](docs/AI_SETUP.md) · [Qwen4 engine source](profiles/qwen4-35b/strata-native/source/README.md) · [Technical reference](docs/AI_REFERENCE.md)

## License

RYZENStrata retains Strata's [MIT license](LICENSE). Model weights and the drafter have their own licenses. [Main model](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) · [DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)
