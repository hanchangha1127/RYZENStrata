# AGENTS.md

Version 0.2.21, engine 0.1.67. These are the upstream base versions.

RYZENStrata serves text on the integrated gfx1151 GPU of AMD Ryzen AI Max+ 395
and 495 systems with at least 64 GiB installed memory. The default model,
ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO Q2_0, supports Windows x64 and native
x86-64 Linux. The Qwen4-35B-A3B UD-Q4_K_M and OrcaRouter abliterated Mix-33G
profiles support Windows x64.
At least 48 GiB of graphics memory is recommended. See [docs/AI_REFERENCE.md](docs/AI_REFERENCE.md)
for product details and [docs/AI_SETUP.md](docs/AI_SETUP.md) for setup from this fork.

Qwen3.8 defaults to 262,144 context tokens with DFlash2 Q4_0. Both Qwen4
profiles default to 1,048,576 tokens and one request slot. A fresh UD-Q4_K_M setup defaults to DFlash2 BF16. Select
`--drafting mtp` to use only the two target GGUF shards and their embedded MTP. Select `--drafting dmtp` when the
user requests the GPU DMTP worker and Piggy12 checkpoint for the standard UD-Q4_K_M target. Mix-33G drafts exclusively with its GGUF's embedded MTP block.
All three use Q8 KV, fused GPU attention and direct SSD reads of the N-gram table.
Keep model numerical work on the GPU. Do not add a fallback that computes it on
the CPU. Tokenization, file reads, GPU scheduling, and API handling are host work.

The desktop app lives in `app/desktop` and `app/host`. The Terminal and Control
live in `terminal`. The default HIP engine lives in `engine`. Its source setup starts at
`START-HERE.bat` or `setup.sh` and requires an engine from this fork. Use
`python terminal/strata.py launch --plan` to view the chosen settings before
downloading models. The default local API listens on `127.0.0.1`.

## When a user gives you this repository URL to set up RYZENStrata

1. Work in a shell on the user's target Ryzen PC. Clone this repository if it is
   missing. Reuse an existing checkout of `hanchangha1127/RYZENStrata`.
2. For OrcaRouter abliterated Mix-33G, use the user's SSD directory containing
   `Qwen4-35B-A3B-abliterated-Mix-33G.gguf`. Run
   `py -3 tools/agent_setup.py --model qwen4-35b-a3b-abliterated-mix-33g --data-dir 'D:\Models\Qwen4-abliterated' --plan`
   on Windows with that directory. The model is distributed through its gated
   publisher repository. For the standard Qwen4-35B-A3B UD-Q4_K_M, run
   `py -3 tools/agent_setup.py --model qwen4-35b-a3b --plan` on Windows.
   Pass `--data-dir` with the folder containing the original GGUFs if the user
   already has them. For 256K, append `--context 262144`. For the default
   Qwen3.8 model, run `py -3 tools/agent_setup.py --plan` on Windows or
   `python3 tools/agent_setup.py --plan` on native x86-64 Linux. Check the
   installed memory and SSD result before proceeding.
3. Run the selected command without `--plan`, keeping the model, data
   directory and context options. It prepares the selected engine, target and
   drafter and starts the local server. UD-Q4_K_M setup downloads missing
   GGUFs. Mix-33G setup prepares the user-supplied GGUF and its embedded MTP.
   See [docs/AI_SETUP.md](docs/AI_SETUP.md).
4. Wait for `RYZENStrata answered at http://127.0.0.1:8080/v1` or the selected
   `--port`. If the requested Qwen4 model and context are already serving an
   active request, setup reports that status and leaves the request slot free
   of test traffic. Report the verified local address and how it was checked.

## Working on the code

- Run the Terminal and Control tests with `python -m pytest terminal/tests/terminal`.
- Run the desktop host tests with `npm test` in `app/host`.
- Use the `cpu-check` CMake preset for host-side tests, and `hip-compile` for the
  gfx1151 engine. Use hardware measurements for performance claims.
- The upstream [AMD HIP guide](docs/AMD_HIP.md) and [Strix Halo guide](docs/STRIX_HALO.md)
  document the engine's implementation and previously measured configurations.

## Contributing a change or report

The rules are in **[CONTRIBUTING.md](.github/CONTRIBUTING.md)**. Read it before you open an issue or a pull request, and
follow it whether a person or an agent writes the text. The short version:

- Start every issue and pull request title with its area: `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]` or
  `[Other]`, for example `[Engine] fix …`. A check on GitHub fails a pull request whose title has no area.
- Search the open and closed issues and pull requests first, and add to a thread that already covers your point.
- Agree the scope in an issue before a large feature, a refactor or a change to a default.
- One problem per pull request. Lead with the problem and the result, then the approach, then the validation
  (passed, failed and not run, kept apart) and the limits.
- A new feature is opt-in, and the default path stays byte-identical to the last release. Say how you checked.
- Build every backend a file touches (CUDA, HIP, SYCL) before asking for review.
- Change a default only where you measured it faster, and show the numbers with what they were measured on.
- Never submit measurements, logs or reproduction steps you did not produce. Mark a finding from reading code as
  unconfirmed static analysis.
- A report from hardware the maintainers do not have is welcome. Follow
  [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md), compare against a same-day run of the build you are
  testing, and say what you did not test.
- Open test requests and the hardware that is wanted are listed in [docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).
