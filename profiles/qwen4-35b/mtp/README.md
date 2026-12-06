# Qwen4-35B-A3B UD-Q4_K_M with embedded MTP

This Windows x64 profile uses the native MTP layer in block 40 of the first Unsloth GGUF. Both the 40-layer target and its drafter run on the Ryzen AI Max+ 395/495 gfx1151 GPU. The default context is 1,048,576 tokens with one request slot, Q8 KV and fused attention. The N-gram table stays in the second GGUF and its rows are read directly from SSD.

## Start on Windows

From the RYZENStrata checkout, supply your model directory and select MTP.

```powershell
py -3 tools/agent_setup.py --model qwen4-35b-a3b --drafting mtp --data-dir 'D:\Models\qwen4'
```

Setup obtains the two Unsloth shards or reuses verified local copies. The first start prepares the small dense MTP pack and indexes the 256 Q5_K MTP experts directly in the first shard. It can reuse verified target assets from a DFlash2 installation. Keep the original GGUFs and the generated `strata-native/assets` and `strata-native/mtp` directories on the SSD.

Double-click `Start-Qwen4-Strata.bat` for later starts. The command window closes once the API reports the requested model, context and MTP mode. The server remains in the background until you run `Stop-Qwen4-Strata.bat`. The model ID is `qwen4-35b-a3b-ud-q4_k_m` at `http://127.0.0.1:8080/v1`.

The target checks every proposal using its full vocabulary and QSA attention. Strata's GPU MTP implementation uses dense draft attention and a fully resident draft KV cache. Its long-context cost and proposal acceptance can differ from a drafter using the original sparse indexer.

## Rebuild

Use the native Qwen4 Windows build procedure with base commit `0c79c1f27e5b79e79ea28a79fe6455a6d096ca89`. Apply `qwen4-native.patch`, `mix-embedded-mtp.patch`, then `ud-embedded-mtp.patch` from the runtime's `strata-native/source` directory. Run `terminal\tools\hip\build_windows.bat` in the patched checkout. Package the resulting executable using `profiles/qwen4-35b/package.py --base-zip BASE_ZIP --mtp-engine BUILT_EXE --out OUTPUT_ZIP` in the current RYZENStrata checkout. The base ZIP is `qwen4-strata-windows-x64-gfx1151.zip` from the original Qwen4 v0.1.0 release. [Base package](https://github.com/hanchangha1127/RYZENStrata/releases/tag/qwen4-35b-v0.1.0) · [Unsloth GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
