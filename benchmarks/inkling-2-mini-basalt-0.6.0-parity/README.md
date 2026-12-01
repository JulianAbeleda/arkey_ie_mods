# Inkling 2 Mini: llama.cpp with Basalt's decode kernels on GGUF vs Basalt 0.6.0

Measured 2026-11-30 to 2026-12-01 on the home RTX 5090 ([../../README.md#test-machine](../../README.md#test-machine)),
GPU capped at 400 W. Question: does Basalt's speed need the `.basalt` file format?

## What ran

- **llama.cpp side:** a local llama.cpp build with Basalt v0.6.0's Inkling 2 Mini decode kernels translated into it as
  ggml ops (one switch per kernel). Prefill keeps llama.cpp's own graph. Model is a GGUF:
  `Inkling-2-Mini-NVFP4-DQ8-HQ8-E8.gguf`, drafter `Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf`. Arm flags: `raw/arms.txt`.
- **Basalt side:** the Basalt v0.6.0 release binary, `basalt serve ... --max-context 262144 --kv fp8`, on a locally
  converted pack `Inkling-2-Mini-NVFP4-MX8-dflash2.basalt`.
- **Driver:** BoltBeam `session-ab`, one 73-turn coding-agent session growing to 258k tokens, recorded history,
  temperature 0, a fresh server per run, page cache dropped, CPU-quiet start gate. Every run below passed the gates.

## Results

| | llama.cpp + Basalt kernels, P4 / P5 (mean) | Basalt 0.6.0, B1 |
|---|---|---|
| decode | 324.9 / 325.5 (**325.2**) tok/s | 320.9 tok/s |
| tok/step, ms/step | 3.581, 11.011 | 3.243, 10.106 |
| acceptance | 0.637 | 0.649 |
| decode <=71k | 370.4 | **381.7** |
| decode <=133k | **374.0** | 348.3 |
| decode <=197k | **310.5** | 306.3 |
| decode <=258k | **289.9** | 287.1 |
| warm prefill | 3,261 ms | **466 ms** |
| time to first token, mean | 3,467 ms | **519 ms** |

P6 (arm BEST, adds a prompt-attention path, 1 run): 322.6 tok/s decode, time to first token 1,639 ms mean.

Decode is a tie (1.013x, 2 runs vs 1). Prefill is not: Basalt's prefill is model-specific (its own tensor-core
attention, 4,096-row chunks). This build keeps llama.cpp's general prefill.

## Limits

- Basalt is one run. llama.cpp is two runs of the headline arm.
- The two sides load different conversions of the same NVFP4 weights (GGUF vs `.basalt`).
- Basalt does not honour `ignore_eos`, so replies end at the model's end of turn and token counts per depth band differ.
  Decode is compared as a rate.
- Replies that loop: Basalt 29 of 72 warm turns, llama.cpp 18 and 19. Loops are easier to draft, so this favours Basalt.
- The session is built from private transcripts and is not published. The translated kernel build is local and not in
  this repo.

## Files

`raw/`: the `session-ab` summary of each run (`basalt-B1.txt`, `llama-P4.txt`, `llama-P5.txt`, `llama-P6.txt`), the
commands, arm definitions and server line, with local paths replaced by `<placeholders>`.
