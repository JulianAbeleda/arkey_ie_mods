# Inkling 2 Mini on stock llama.cpp 8e23278c7: no draft vs a DFlash2 draft head

Measured 2026-11-28 on an RTX 5090. Upstream llama.cpp master `8e23278c7` (build 12826), **unmodified**: none of this
repo's mods are applied in any number below except the one row marked "ported build". Machine:
[../../README.md#test-machine](../../README.md#test-machine) (GPU capped at 400 W for these runs).
Raw record: `runs.json` (build commands, arms files, server line, every command and its full output, with local paths
replaced by placeholders listed in the file).

## Setup

- Model: `Inkling-2-Mini-NVFP4.gguf` (xylolabs).
- Draft head: public DFlash2 head, BF16, `maternion/Inkling-2-Mini-DFlash2-GGUF` rev `f2eb9995`
  (`Inkling-2-Mini-DFlash2-Draft-BF16.gguf`, sha256 `bd03f494...464d`, full hash in `runs.json`).
- Build: `cmake -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_NATIVE=ON`, CUDA 13.2, target `llama-server`.
- Server, every arm:

```
llama-server -m Inkling-2-Mini-NVFP4.gguf -ngl 99 -c 262144 -np 1 -fa on -ctk q8_0 -ctv q8_0 --temp 0 \
  --cache-ram 0 -lm dio -fit off --no-warmup --log-verbosity 3
```

- Draft arms add:
  - DF7: `-md Inkling-2-Mini-DFlash2-Draft-BF16.gguf -ngld 99 --spec-type draft-dflash2 --spec-draft-n-max 7`
  - NGMOD_BS: the same with `--spec-type draft-dflash2,ngram-mod -bs` (an n-gram speculator beside the head, and
    backend sampling).

## Method

- Driver: BoltBeam `session-ab`. A 24-turn public coding session (24 LiveCodeBench problems with forced reply lengths,
  each arm keeps its own history), sent one turn at a time at temperature 0. The context is allocated at 262,144
  tokens, but this session only reaches about 52k tokens deep.
- A fresh server per run, page cache dropped before each run, GPU power capped at 400 W, a start gate on CPU quiet
  before every run. Every run listed here passed the tool's validity gates (0 contaminated turns).
- Run 09: STOCK and DF7, 2 runs each, order `STOCK DF7 | STOCK DF7`.
- Run 03: DF7, NGMOD_BS and NGMOD_BS_K, 2 runs each, order `DF7 NGMOD_BS NGMOD_BS_K | NGMOD_BS NGMOD_BS_K DF7`.
- `session-ab` prints two decode figures per run: "decode identity" (all 24 turns, generated tokens over decode steps
  times step time) and "warm decode" (turn 1 left out). Both are quoted as printed.

## Results

### Run 09: no draft vs the DFlash2 draft head

| arm | decode identity, run 1 / run 2 | warm decode, run 1 / run 2 | tokens a step | ms a step, run 1 / run 2 |
|---|---|---|---:|---|
| STOCK, no draft | 105.3 / 105.2 tok/s | 105.2 / 105.2 tok/s | 1.000 | 9.497 / 9.503 |
| DF7, DFlash2 head | 207.3 / 206.7 tok/s | 205.8 / 205.2 tok/s (mean 205.5) | 4.348 | 20.968 / 21.028 |

- Decode by depth, run 1 (tok/s, <=11k / <=26k / <=41k / <=52k): STOCK 109.2 / 106.0 / 103.1 / 101.1;
  DF7 208.9 / 213.2 / 199.2 / 199.7.
- DF7 acceptance 0.479, 6.99 drafted tokens a step.
- Warm prefill: STOCK 1002 / 1001 ms, DF7 1059 / 1064 ms.

### Run 03: the head alone vs head + ngram-mod + backend sampling

| arm | decode identity, run 1 / run 2 | warm decode, run 1 / run 2 | tokens a step | ms a step, run 1 / run 2 |
|---|---|---|---:|---|
| DF7, head alone | 209.3 / 208.4 tok/s | 207.8 / 206.9 tok/s | 4.348 | 20.770 / 20.861 |
| NGMOD_BS, head + `ngram-mod` + `-bs` | 221.1 / 220.5 tok/s | 219.5 / 218.9 tok/s | 4.690 | 21.212 / 21.270 |
| NGMOD_BS_K, same + one generated kernel, ported build (not stock) | 221.2 / 221.0 tok/s | 219.5 / 219.3 tok/s | 4.690 | 21.205 / 21.223 |

- Means of the two decode identity figures (derived): DF7 208.85, NGMOD_BS 220.8 tok/s.
- NGMOD_BS acceptance 0.473, 7.80 drafted tokens a step; DF7 0.479, 6.99.
- NGMOD_BS_K is listed for completeness: it runs the same settings on a build with an external-kernel hook and one
  generated kernel. It is within run-to-run noise of NGMOD_BS and is not part of the stock result.

## Caveats

- **Replies differ between arms.** At temperature 0, DF7's replies match STOCK's on 0 of 24 turns (both runs), and
  NGMOD_BS's match DF7's on 1 of 24. So the arms generate different text of the same forced lengths, and `session-ab`
  refuses to report a speed delta (each run's result line reads FAILED on that rule; the runs themselves are valid).
  No quality run was made. The tok/s figures are each arm's own speed, not a verified like-for-like gain.
- 2 runs an arm, one machine, one session. Run-to-run spread is under 1%.
- The session reaches about 52k tokens of the 262,144-token context; deeper context was not measured here.
- Speed only, batch 1, one RTX 5090 at 400 W.

## Reproduce

Build upstream `8e23278c7` with the cmake line in `runs.json`, download the model and the draft head, and start the
server lines above. Any long multi-turn coding session at batch 1 exercises the same paths; the numbers above hold only
for this session and machine.
