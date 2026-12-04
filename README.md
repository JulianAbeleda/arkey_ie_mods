# Arkey inference engine mods

Patches that make llama.cpp faster on long chats with big mixture-of-experts models. Each one is off until you turn it
on, and off means plain llama.cpp.

On a 128k-token coding chat, the first 13 together made llama.cpp **2.92x faster** than stock, with the same answers
(measured on llama.cpp 1.0.0, retired 2026-11-24: [Benchmarks](#benchmarks)).

## Versions

| engine | version | series mods | verified build |
|---|---|---|---|
| llama.cpp | b12681 | 41 | yes (tested tree) |
| llama.cpp | b12521 | 34 | yes (tested tree) |
| llama.cpp | 8e23278c7 | 18: 9 identical, 9 untested | yes (tested tree) |
| llama.cpp | 7592b61d3 | 6 | no: the measured trees are gone |
| vLLM | 0.31.0 | 2 | no: measured on a ROCm build, not this one |

llama.cpp 1.0.0 (b12359) is retired: at most two llama.cpp versions are kept, upstream master as the stock
reference plus the latest port, and 1.0.0 was superseded by b12521 and the b12681 port. Its patches stay in
`engines/llama.cpp/1.0.0/` as history. `index.json` is the full list; each version's `mods.json` has every mod's
switch, output label, gain and limits.

## Install

Needs an NVIDIA GPU, CUDA and CMake. Two commands:

```
brew install JulianAbeleda/tap/boltbeam
boltbeam mods apply
```

`boltbeam mods apply` (BoltBeam 0.3.30 or later) fetches this repo into BoltBeam's own folder and uses the newest commit
it can read (`requires.boltbeam` in index.json); offline, the commit that BoltBeam release pins. It says which commit
and why; `--pin COMMIT` uses exactly one. A clone you name in `BOLTBEAM_IE_MODS` is used as it is, never fetched into.
It applies only mods of a version marked verified, builds them into a copy of the llama.cpp source BoltBeam runs
(`--src` to name another) and checks each one is on.

It is the supported way to build: it configures the build with the base commit, and without that the bundled GPU
kernels don't load. The patches themselves are in `engines/<engine>/<version>/patches/`.

## Run

A run on a modded build sets its mods' switches, except the ones that can change the text: `mtp-share-head` is
built but left off (set `LLAMA_MTP_SHARE_HEAD=1` to opt in). To go back to stock, unset the variables.

`boltbeam tune MODEL.gguf --engine llama.cpp --context 131072` works out the flags for your machine, including how
much spare GPU memory goes to caching experts.

Kernels: builds exist for sm_120 (RTX 5090) only. On other chips the engine's own kernels run.

## Benchmarks

Stock llama.cpp v1.0.0 against the same version with patches 01-13 on, on the same 59-turn, 128k-token coding chat,
3 runs each. 1.0.0 is retired; these are the published whole-stack numbers until a live version is benchmarked the
same way. Per-mod gains on b12521 and b12681 are in their `mods.json`.

| | stock | with mods | |
|---|---|---|---|
| whole session (wall time) | 485 s | 166 s | **2.92x faster** |
| decode | 77 tok/s | 226 tok/s | 2.93x |
| prefill per turn | 2.61 s | 0.83 s | 3.14x |
| time to first token per turn | 2.71 s | 0.94 s | 2.9x |

Same answers: the patches give identical output. The recommended flags change rounding slightly, so we also checked
quality on MMLU-Pro and LiveCodeBench: no loss against stock.

Against Strata on the same machine and chat, 3 paired runs: decode 226.5 against 208.6 tok/s (1.086x), whole chat
1.024x; Strata reads each new message faster (780 ms against 830). Every number:
[vs-strata.md](benchmarks/llama.cpp-1.0.0-0.3.26/vs-strata.md).

Also measured on 1.0.0: every expert on the GPU with a draft that keeps only its hottest experts (`rs-one-copy`,
`cublas-shared`, `boltbeam derive hot-draft`) was 8.3% faster per session on this chat; at 256k on a 32 GB card,
`kv-stream` with every expert on the GPU ran a 116-turn chat 19.8% faster per session.

Full method, every run and how to reproduce:
[benchmarks/llama.cpp-1.0.0-0.3.26](benchmarks/llama.cpp-1.0.0-0.3.26/README.md).

Latest Flash-Next, on llama.cpp b12681 with mods, 256k context, 57-turn coding session, 450 W, 1 pair (2026-11-25):
decode 247.9 tok/s with the exact mods (build at mods `7aa3ad8`), 261.1 tok/s with `draft-vocab-subset` added
(+5.3%, replies identical 57/57 between the two).

kv-stream against Strata at 256k on a rented RTX 5090, one run each in two separate jobs (untimed box, ~5% drift between jobs): [benchmarks/llama.cpp-1.0.0-kv-stream-vs-strata-256k](benchmarks/llama.cpp-1.0.0-kv-stream-vs-strata-256k/README.md).

Inkling 2 Mini on stock, unmodified llama.cpp 8e23278c7 (no mods), no draft against a DFlash2 draft head, 2 runs each:
[benchmarks/inkling-2-mini-stock-llama.cpp-8e23278c7](benchmarks/inkling-2-mini-stock-llama.cpp-8e23278c7/README.md).

Inkling 2 Mini, llama.cpp with our decode kernels on GGUF against Basalt 0.6.0, 73-turn session to 258k,
1 run each: decode 319.6 against 320.9 tok/s, time to first token 1.4 s against 0.5 s. The kernel build is local and
not in this repo yet:
[benchmarks/inkling-2-mini-basalt-0.6.0-parity](benchmarks/inkling-2-mini-basalt-0.6.0-parity/README.md).

### Test machine

- GPU: NVIDIA RTX 5090 32 GB, capped at 450 W
- CPU: AMD Ryzen 7 5800X (8 cores)
- RAM: 32 GB DDR4-2667
- Board: ASRock B550M-ITX/ac, PCIe 4.0 x16
- Software: NVIDIA driver 595.99.02, CUDA 13.2, Ubuntu (Linux 6.8)
- Model: Qwen3.8-Flash-Next GSQ-RCO Coder IQ1_M (ISTA-DASLab) with its MTP draft head
- One request at a time, temperature 0

## License

MIT. Patch lines taken from an engine keep that engine's license: [DETAILS.md](DETAILS.md#license).
