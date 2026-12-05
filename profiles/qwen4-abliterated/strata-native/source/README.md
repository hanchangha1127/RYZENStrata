# Mix-33G Windows HIP runtime

The Mix-33G binary uses the Qwen4 `q4_lite` geometry and HIP `gfx1151` backend. The target and embedded drafter use the same GGUF. The packaged configuration turns off the RDNA hyper-connection kernel specialized for 2,560 hidden units. The 2,048-unit Qwen4 layers use the dimension-aware GPU kernel.

## Build the executable

Use the Windows HIP toolchain described in the Qwen4 build instructions. In a separate checkout, apply the two patches in order to commit `0c79c1f27e5b79e79ea28a79fe6455a6d096ca89`. The commands assume the current directory is the root of the RYZENStrata checkout containing this profile.

```powershell
$checkout = (Get-Location).Path
git clone https://github.com/hanchangha1127/RYZENStrata.git ..\mix33-build
Push-Location ..\mix33-build
git checkout --detach 0c79c1f27e5b79e79ea28a79fe6455a6d096ca89
git apply "$checkout\profiles\qwen4-35b\strata-native\source\qwen4-native.patch"
git apply "$checkout\profiles\qwen4-abliterated\strata-native\source\mix-embedded-mtp.patch"
.\terminal\tools\hip\build_windows.bat
Pop-Location
```

## Build the release ZIP

Download the Windows `qwen4-strata-windows-x64-gfx1151.zip` asset from the Qwen4 v0.1.0 release. The packaging script verifies this base archive, reuses its HIP libraries and Terminal host, applies `mix-terminal.patch`, and installs the rebuilt executable as `strata-mix-mtp.exe`. The input GGUF, prepared model data, local settings and logs are outside the package. [Base runtime](https://github.com/hanchangha1127/RYZENStrata/releases/tag/qwen4-35b-v0.1.0)

```powershell
py -3 profiles/qwen4-abliterated/package.py --base-zip .\qwen4-strata-windows-x64-gfx1151.zip --engine ..\mix33-build\dist\strata-windows-x64-hip\strata.exe --out .\qwen4-abliterated-windows-x64-gfx1151.zip
```
