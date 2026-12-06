# Qwen4 UD-Q4_K_M with DMTP on Radeon gfx1151

This Windows profile serves the original two Unsloth target GGUFs with the Piggy12 DMTP checkpoint. The embedded MTP layer proposes the first token. A five-layer GPU draft model takes that token and its predictive hidden state and proposes up to six more. The native HIP target verifies the combined block and commits the accepted prefix.

## Install and start

From the checkout, select your model folder on a local SSD.

```powershell
py -3 tools/agent_setup.py --model qwen4-35b-a3b --drafting dmtp --data-dir 'D:\Models\qwen4'
```

Append `--no-start` to prepare the runtime and weights and leave the server stopped.

Setup reuses the target and MTP assets, verifies the DMTP weights and records a gfx1151-capable ROCm PyTorch interpreter for the worker. On a machine with the compatible interpreter use `STRATA_DMTP_PYTHON` to select it explicitly. If setup needs to install the tested Windows PyTorch runtime, it uses a private Python 3.12 environment and AMD's wheel index. The BF16 checkpoint and publisher configuration are installed in `strata-native/dmtp`. [DMTP model](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp/tree/dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe) · [AMD PyTorch instructions](https://developer.amd.com/playbooks/pytorch-rocm-llms/)

Double-click `Start-Qwen4-Strata.bat` to start both processes. The window closes when the requested model, context and drafter are ready. `Stop-Qwen4-Strata.bat` stops the target and the worker. Use `http://127.0.0.1:8080/v1` and model ID `qwen4-35b-a3b-ud-q4_k_m`. The configured context defaults to 1,048,576 tokens for a single request slot.

## Runtime

The target and embedded MTP use Q8 KV. The external DMTP worker keeps its BF16 KV on the same GPU, using sliding attention on the first four layers and full attention on the fifth. Token embeddings and output weights come from the first target GGUF. N-gram rows are read directly from the SSD. Tokenization, scheduling and IPC byte transfers use the host. Model tensor arithmetic runs on the Radeon. The checkpoint declares 262,144 positions; enabling the target's 1M context alone does not establish draft quality at 1M input depth.

The HTTP server reports `drafting=dmtp` in `/metrics`. For a completed generation, `timings.dmtp_suffix_n` and `timings.dmtp_suffix_n_accepted` count proposals and acceptances after the native MTP token. These counters distinguish a DMTP continuation from a native-MTP-only proposal.

The serving profile rebuilds the target and draft prefix for each request. Prior-chat cache reuse is disabled because the target's saved snapshots do not include the external worker's KV. IPC transfers are bounded by the 512-token prefill chunk.

## Build and validation status

Start from the Qwen4 v0.2.0 [embedded-MTP source stack](https://github.com/hanchangha1127/RYZENStrata/blob/main/profiles/qwen4-35b/mtp/README.md#rebuild), then apply `ud-dmtp-serve.patch` to the same checkout before building the HIP executable. Build the gfx1151 draft DLL from `worker/dmtp_flash.hip` using the [worker build instructions](https://github.com/hanchangha1127/RYZENStrata/blob/main/profiles/qwen4-35b/dmtp/worker/README.md). Run `package.py --base-zip QWEN4_V0_2_0_ZIP --engine BUILT_EXE --flash-dll BUILT_DLL --out OUTPUT_ZIP`. The ZIP contains the serving code; the installer obtains the checkpoint separately.

The earlier isolated greedy bridge verified DMTP continuation acceptance on the Radeon 8060S. This release adapts that path to the HTTP server. The initial serving build was compiled and packaged with end-to-end HTTP generation still unverified.
