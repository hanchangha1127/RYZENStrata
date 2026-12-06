# OrcaRouter Qwen4-35B-A3B abliterated Mix-33G

This Windows x64 profile serves the Mix-33G GGUF on the integrated Radeon `gfx1151` GPU of Ryzen AI Max+ 395 and 495 systems. It defaults to a 1,048,576-token context, one request slot, Q8 K/V caches and fused GPU attention. The target and its embedded multi-token prediction (MTP) layer run on the GPU. The host handles tokenization, file I/O and GPU scheduling.

## Install from the checkout

1. Use a machine with at least 64 GiB of installed memory, an AMD graphics driver, and 64-bit Python 3.10 or later with the Windows `py` launcher. At least 48 GiB of GPU-accessible memory is recommended.
2. Use your access to the gated OrcaRouter repository to obtain `Qwen4-35B-A3B-abliterated-Mix-33G.gguf`. Put this single 33,102,024,960-byte file on a local SSD and allow room for the prepared runtime files. The RYZENStrata release distributes the runtime. The model weights come from their publisher. [Model repository](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF) · [Windows runtime release](https://github.com/hanchangha1127/RYZENStrata/releases/tag/qwen4-abliterated-v0.1.1)
3. From the RYZENStrata checkout, replace the example directory below with the directory containing your GGUF. Preview the settings, then run setup.

```powershell
py -3 tools/agent_setup.py --model qwen4-35b-a3b-abliterated-mix-33g --data-dir 'D:\Models\Qwen4-abliterated' --plan
py -3 tools/agent_setup.py --model qwen4-35b-a3b-abliterated-mix-33g --data-dir 'D:\Models\Qwen4-abliterated'
```

Keep the GGUF beside the generated `strata-native` directory for subsequent starts. Double-click `Start-Qwen4-Abliterated.bat` in the model directory. The command window closes when the API reports the requested model and context are loaded. The server continues in the background. Double-click `Stop-Qwen4-Abliterated.bat` to stop it. If startup fails, the window stays open with the error.

The default local API is `http://127.0.0.1:8080/v1` and the model ID is `qwen4-35b-a3b-abliterated-mix-33g`.

## Weight and cache placement

The 40-layer target reads all 256 routed experts per layer directly from the GGUF into its GPU expert cache. The N-gram table (`per_layer_token_embd.weight`) stays in the same GGUF on SSD. The engine reads the IQ4_NL rows needed for the current input using direct I/O. The table contains 160,003,584 rows and occupies 11,520,258,048 bytes.

The file declares one MTP layer in `qwen4exp.nextn_predict_layers` and contains its tensors in `blk.40`. The HIP drafter reads its projections and 256 Q5_K experts from this model. It uses dense draft attention with GPU-resident Q8 KV (`--mtp-window 0`), which can have a different cost and acceptance rate at long context from the reference MTP sparse indexer. The target verifies each proposed token using its own QSA attention and the configured 1M context.

## Validation scope

The 1M setting configures the context window shared by the prompt and generated tokens. On a Ryzen AI Max+ 395, a greedy counting request produced the numbers 1 through 20 in order and the target accepted 44 of 50 MTP proposals. A Korean arithmetic request returned 63 for seven times nine. These checks covered loading and short generation with 1M configured. The full window was not filled.
