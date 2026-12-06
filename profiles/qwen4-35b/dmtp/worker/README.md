# Qwen4 DMTP GPU worker

The Windows worker uses the two original Unsloth UD-Q4_K_M GGUF shards and the Piggy12 BF16 draft checkpoint. Place the checkpoint's `model.safetensors` and `config.json` beside `worker.py`. Both digests are verified during startup. The worker reads the packed Q5_K token embedding and Q8_0 output matrices from the first target shard. It dequantizes rows, applies the learned rank-256 T1 residual, scores the full target vocabulary and walks the six candidate-selector edges on the GPU. [Checkpoint and configuration](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp/tree/dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe)

The native target passes newly committed rows from five target layers and the native MTP hidden state through a private per-run directory. The host transfers their bytes. The worker projects each committed feature row once for its request. Four sliding-attention layers retain up to 2,048 prefix positions each. One full-attention layer retains the committed prefix as BF16 K/V on the GPU. Eight temporary query slots allow bidirectional draft attention without committing speculative candidates. A new request epoch resets the valid prefix length. The original prompt and output are verified by the target.

## Fused HIP attention

`dmtp_flash.hip` exports `dmtp_attention` for BF16 queries of shape `[T,16,256]` and K/V of shape `[K,2,256]`. Its two HIP kernels compute and merge partitioned softmax numerators and denominators on the current PyTorch HIP stream. Place the resulting DLL in the same directory as `hip_flash.py`.

To build the DLL, open the x64 Visual Studio developer command prompt with the ROCm Windows SDK installed. Set `HIP_PATH` to the SDK directory containing `lib\llvm`, `lib\amdhip64.lib` and the device bitcode, then run this command in the worker source directory.

```bat
"%HIP_PATH%\lib\llvm\bin\clang++.exe" -std=c++17 -O2 -x hip "--rocm-path=%HIP_PATH%" "--rocm-device-lib-path=%HIP_PATH%\lib\llvm\amdgcn\bitcode" --offload-arch=gfx1151 -shared dmtp_flash.hip -L"%HIP_PATH%\lib" -lamdhip64 -o dmtp_flash.dll
```

The release launcher starts and stops the worker with the local server. A ROCm build of PyTorch with gfx1151 support is required. The worker announces readiness after an actual GPU warm-up and emits an error if the checkpoint, architecture or GPU path is incompatible.
