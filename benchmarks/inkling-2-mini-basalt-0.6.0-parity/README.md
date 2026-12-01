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

Headline: P7, arm BESTAB4, the frozen best setup (1 run).

| | llama.cpp + Basalt kernels, P7 | Basalt 0.6.0, B1 |
|---|---|---|
| decode | 319.6 tok/s | 320.9 tok/s |
| tok/step, ms/step | 3.568, 11.165 | 3.243, 10.106 |
| acceptance | 0.655 | 0.649 |
| decode <=71k | 327.8 | **381.7** |
| decode <=133k | 323.9 | **348.3** |
| decode <=197k | **341.8** | 306.3 |
| decode <=258k | **294.4** | 287.1 |
| warm prefill | 1,194 ms | **466 ms** |
| time to first token, mean / max | 1,427 / 2,556 ms | **519 / 1,236 ms** |

Other setups, same session:

| setup | runs | decode | time to first token, mean |
|---|---|---|---|
| P4/P5, arm XBQ2DPGC (fastest decode) | 2 | 325.2 tok/s (324.9 / 325.5) | 3,467 ms |
| P6, arm BEST | 1 | 322.6 tok/s | 1,639 ms |
| P7, arm BESTAB4 | 1 | 319.6 tok/s | 1,427 ms |

Decode is a tie: 0.996x to 1.013x of Basalt across setups. Prefill is not: Basalt's prefill is model-specific (its own
tensor-core attention, 4,096-row chunks). This build keeps llama.cpp's general prefill, and the setups that cut time to
first token cost a few tok/s of decode.

## Limits

- Basalt is one run. P7 is one run. P4/P5 is two runs of the same arm.
- The two sides load different conversions of the same NVFP4 weights (GGUF vs `.basalt`).
- Basalt does not honour `ignore_eos`, so replies end at the model's end of turn and token counts per depth band differ.
  Decode is compared as a rate.
- Replies that loop: Basalt 29 of 72 warm turns, llama.cpp 18 to 22. Loops are easier to draft, so this favours Basalt.
- The session is built from private transcripts and is not published. The translated kernel build is local and not in
  this repo.

## Files

`raw/`: the `session-ab` summary of each run (`basalt-B1.txt`, `llama-P4.txt` to `llama-P7.txt`), the
commands, arm definitions and server line, with local paths replaced by `<placeholders>`.
