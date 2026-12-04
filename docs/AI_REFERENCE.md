# RYZENStrata technical reference

RYZENStrata serves text on Ryzen AI Max+ 395 and Ryzen AI Max+ PRO 495 systems with an integrated `gfx1151` Radeon GPU and at least 64 GiB of installed memory. A 48 GiB or larger graphics memory budget is recommended. The 395 and 495 use Radeon 8060S and Radeon 8065S graphics respectively. [AMD GPU specifications](https://rocmdocs.amd.com/en/develop/reference/gpu-specs.html)

## Qwen4-35B-A3B inference

Select `--model qwen4-35b-a3b` during Windows setup. The API model ID is `qwen4-35b-a3b-ud-q4_k_m`. The profile uses the native HIP engine, Unsloth UD-Q4_K_M target and Magnitude BF16 DFlash2 drafter. It supports a single request slot at either 262,144 or 1,048,576 context tokens and defaults to the latter.

The target and drafter run on the GPU with Q8 KV and fused attention. The engine reads routed experts from the original first shard and reads N-gram rows directly from the second shard on SSD. The CPU handles tokenization, disk reads, API requests and GPU scheduling. [Qwen4 profile and engine details](../profiles/qwen4-35b/README.md)

## Qwen3.8-Flash-Next inference (default)

- The 256K default is 262,144 tokens. K and V use the engine's `int8` cache mode by default.
- The native GPU path uses fused QSA attention with online softmax for prompt processing. Decode uses the GPU's paged attention path.
- The main weights are prepared from the publisher's Q2_0 shards. The second shard supplies the N-gram table. The prepared table stays on SSD and the engine reads its rows with direct I/O.
- The routed experts stay in the first GGUF on disk. The small `native_experts.txt` index records offsets so the HIP engine can fill its GPU expert cache directly from the GGUF. Setup creates no separate `experts.bin` weight copy.
- On Windows, expert loading uses unbuffered SSD reads with a bounded host staging buffer. In a before-and-after run on a Ryzen AI Max+ 395 with 64 GiB installed and 48 GiB assigned to graphics, filling all 24,576 GPU expert slots took 128.1 seconds with mapped reads and 8.5 seconds with unbuffered reads.
- Keep `dense.bin` and `index.txt` in the prepared pack. The current loader reads some non-expert tensors from `dense.bin`, including the final hyper-connection normalization and projections. Deleting it would leave missing tensor data on the next load.
- The DFlash2 drafter uses Q4_0 weights. See the [original drafter](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2).
- The server detects the language of the latest user message and selects an English (40,525 tokens), Korean (47,493), Japanese (99,528), Chinese (96,014) or French (46,211) draft vocabulary. All five include English and code. Neutral follow-ups can inherit the previous user language, and a conversation without a recognizable language defaults to English. Short Han-only text can be ambiguous between Japanese and Chinese. The engine switches the draft output head on the GPU between requests and reuses it for consecutive requests in the same language. The target model verifies with its full vocabulary. An explicitly selected draft vocabulary stays fixed.
- On Windows gfx1151 the engine uses matrix cores for Q2_0 expert prefill and batched DFlash2 context updates. Small verification windows use GPU matrix-vector kernels selected for the model's actual projection shapes. Floating-point rounding can differ between kernels.
- A 64 GiB Windows system uses an 8,192-token automatic prefill chunk to leave memory for pinned verification buffers. The default context window is 262,144 tokens.
- A single-request Windows launch prices the actual prefill buffers before sizing the expert cache (`STRATA_OWNED_PRICE=exact`) and places token embeddings on the GPU when space permits (`STRATA_EMBED_VRAM=1`). With 16 GiB dedicated and 32 GiB shared on a Ryzen AI Max+ 395, the 8,192-token buffers were priced at 2,712 MiB plus a 64 MiB margin. This allowed all 24,576 routed experts and the 260 MiB embedding to fit with 256K Q8 KV and DFlash2. GPU allocations can use both dedicated and shared memory. Available memory at launch affects placement.
- HIP performs model compute. The host still runs the API, tokenizer, file reads, and GPU scheduling.

The publisher reports 37.6 GB for the transformer weights and 28.8 GB for the N-gram table. These file sizes do not include the Q8 KV cache, draft model, scratch buffers, or operating-system use. A 64 GiB system with 48 GiB assigned to graphics meets the hardware target. Whether it can run the full context depends on the driver and available memory. [Model size breakdown](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF#memory-requirements)

| Component | Size on disk |
| --- | ---: |
| Q2_0 routed experts, all gate, up and down matrices | 33.974 GB (31.641 GiB) |
| Other Q2_0 tensors, including shared experts, attention and Gated DeltaNet | 3.639 GB (3.389 GiB) |
| GGUF header and metadata | 0.011 GB |
| N-gram table, separate SSD shard | 28.800 GB (26.822 GiB) |
| Default DFlash2 Q4_0 Strata pack (BF16 selector) | 0.522 GB (498 MiB) |
| Alternate Strata pack with Q4_0 selector | 0.340 GB (324 MiB) |

The Q2_0 figures come from the [first GGUF shard](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/blob/8f752f8ae475984833f74edf84d9e43c5d1eaf98/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf) tensor directory. These weights are stored in mixed quantization. The drafter size is the packed file size.

## Local APIs

| API | Default address or endpoint |
| --- | --- |
| OpenAI base URL | `http://127.0.0.1:8080/v1` |
| Chat Completions | `POST /v1/chat/completions` |
| Responses | `POST /v1/responses` |
| Anthropic Messages | `POST /v1/messages` |

Use the API key from the current configuration if authentication is enabled. See the [setup guide](AI_SETUP.md) for the source entry points.
