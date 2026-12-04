# Qwen4-35B-A3B native engine

This source overlay targets the Unsloth UD-Q4_K_M two-shard target and the Magnitude BF16 GGUF conversion of the RadixArk Qwen4 DFlash2 drafter on Windows x64 and Radeon gfx1151. The engine uses the Qwen4 40-layer trunk, the ten QSA attention layers, the 256 experts per layer and the model's original 1,048,576-token RoPE positions.

## Rebuild from source

Use a separate checkout for this geometry. The patch applies to RYZENStrata commit 0c79c1f27e5b79e79ea28a79fe6455a6d096ca89. The Windows HIP build needs Visual Studio C++ Build Tools, CMake, Ninja and Python. The build script can reuse a ROCm environment through ROCM_VENV.

```powershell
git clone https://github.com/hanchangha1127/RYZENStrata.git qwen4-build
cd qwen4-build
git checkout --detach 0c79c1f27e5b79e79ea28a79fe6455a6d096ca89
git apply ..\qwen4-native.patch
.\terminal\tools\hip\build_windows.bat
```

Place qwen4-native.patch beside the new checkout for this example. The package is written to dist/strata-windows-x64-hip. The source base, upstream pull requests, tested binary digest and patch digest are recorded in PROVENANCE.json.

## Prepare the local files

In an installed runtime with the patched terminal/ tools and Python dependencies, run the following from the runtime directory.

```powershell
python prepare_assets.py --model-dir ..
```

Preparation hashes the two target shards and the BF16 draft GGUF, creates a thin dense projection view with fused tensor rows split in Qwen4 order and writes a small routed-expert offset index. The original first GGUF supplies the routed expert weights directly. The original second GGUF supplies 160,003,584 IQ4_NL engram rows using unbuffered SSD reads. The native pack stores some small projections as BF16 with round-to-nearest-even conversion. Its conversions.json records the conversions and rounding errors.

The runtime's DFlash2 pack preserves every original BF16 linear matrix and selector codebook from the local GGUF. Its HIP kernel multiplies BF16 weights by Q8-quantized activations with FP32 accumulation. Norms and convolution base tensors are widened to FP32. The five-layer causal drafter taps block inputs at 19, 23, 27, 31 and 35. The original GGUF files retain their published metadata and tensor contents.

## Sources

The patch integrates the upstream target, drafter geometry and causal attention changes with the existing RYZENStrata HIP GPU-only path. It includes local changes for in-place expert reads, the native Q4 family row layout, Qwen4 serving and local asset preparation. [Qwen4 target integration](https://github.com/Niko1221/Strata/pull/7774) · [DFlash2 shape integration](https://github.com/Niko1221/Strata/pull/7797) · [Causal draft block attention](https://github.com/Niko1221/Strata/pull/7810)

Target and drafter weights are distributed by their respective publishers. [Target GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Drafter GGUF](https://huggingface.co/magnitudedev/Qwen4-35B-A3B-GGUF) · [Original drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)