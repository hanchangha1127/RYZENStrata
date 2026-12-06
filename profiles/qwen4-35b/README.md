# Qwen4-35B-A3B for Ryzen AI Max+

The Windows x64 standalone package serves the Unsloth UD-Q4_K_M model with its native 1,048,576-token context on a Radeon gfx1151 GPU. It runs a single request at a time. It uses Q8 KV, fused QSA attention, direct SSD reads of the N-gram table and the Magnitude DFlash2 drafter. The two target shards supply the original expert tensors and N-gram rows.

For GPU DMTP, select `--drafting dmtp` with the agent installer. [DMTP serving](https://github.com/hanchangha1127/RYZENStrata/blob/main/profiles/qwen4-35b/dmtp/README.md)

For the embedded MTP option, select `--drafting mtp` with the agent installer. This uses only the two original target shards. [Embedded MTP setup](https://github.com/hanchangha1127/RYZENStrata/blob/main/profiles/qwen4-35b/mtp/README.md)

## Install from the repository on Windows

Install 64-bit Python 3.10 or later and the AMD graphics driver. Run these commands at the root of the RYZENStrata checkout.

```powershell
py -3 tools/agent_setup.py --model qwen4-35b-a3b --plan
py -3 tools/agent_setup.py --model qwen4-35b-a3b
```

Add `--data-dir "D:\Models\Qwen4"` with your local SSD folder to either command. Setup fetches any missing GGUFs and installs the Windows HIP runtime beside the model. It starts the server in the background and verifies a chat request. The default context is 1,048,576 tokens. To install or launch with 256K, pass `--context 262144`.

## Start with the standalone Windows package

1. Put the three model files below together on a local SSD.
2. Extract `qwen4-strata-windows-x64-gfx1151-v0.1.2.zip` beside them. Install 64-bit Python 3.10 or later with the Windows `py` launcher.
3. Double-click `Start-Qwen4-Strata.bat`. The first start prepares the model and its Python environment. The command window closes when the API reports the requested model and context are loaded. The server continues in the background. Double-click `Stop-Qwen4-Strata.bat` to stop it. If startup fails, the window stays open with the error.

| Local file | Publisher |
| --- | --- |
| `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` and `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| `Qwen4-35B-A3B-DFlash2-BF16.gguf` | [Magnitude](https://huggingface.co/magnitudedev/Qwen4-35B-A3B-GGUF) |

Use `http://127.0.0.1:8080/v1` with model ID `qwen4-35b-a3b-ud-q4_k_m`. Set `--port` to choose another loopback port. To use a shorter context, stop Qwen4 and run:

```powershell
.\Start-Qwen4-Strata.bat --context 256k
```

The target verifies DFlash2 proposals on the GPU with a window of up to eight tokens. The native draft pack retains the original BF16 matrices and selector codebooks. Its HIP matrix kernels use Q8 activations and FP32 accumulation. The host handles tokenization, file reads and scheduling. The N-gram table stays in the original second shard; only the rows for the current inputs are needed. GPU memory on a Ryzen APU includes dedicated and shared memory. The 1M profile needs more GPU-accessible memory than the 256K profile. It uses the model's trained RoPE positions.

The release contains the HIP runtime and preparation tools. The model weights are obtained from their publishers. Keep the original GGUFs and the generated `strata-native/assets` folder for later starts.

To measure the loaded server, run the existing Strata `standard-v1` workload with its performance and sanity checks. Choose a new output directory each time.

```powershell
.\strata-native\.venv\Scripts\python.exe .\strata-native\terminal\strata.py bench run --suite standard-v1 --url http://127.0.0.1:8080 --out .\qwen4-benchmark
```

[Windows release](https://github.com/hanchangha1127/RYZENStrata/releases/tag/qwen4-35b-v0.1.2) · [Source and rebuild instructions](strata-native/source/README.md)
