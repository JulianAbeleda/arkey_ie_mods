# kv-stream vs Strata at 256k: one run each, on a rented RTX 5090 (2026-11-18)

**Read this first.** One run per arm. Two separate jobs on the same rented RTX 5090, a few hours apart, not
alternating pairs. The run notes marked this box **untimed** at the time: "UNTIMED box: the host CPU, PCIe and RAM differ
from home. Speeds here are same-box relative only, never claims." It is published now with the owner's approval and
these labels. The paired, 3-run comparison against Strata is the 128k one: [../llama.cpp-1.0.0-0.3.26/vs-strata.md](../llama.cpp-1.0.0-0.3.26/vs-strata.md).

Raw record: `vs-strata.json` (the environment file, the Strata wrapper, each job's command, its printed summary and the
full `session-ab` JSON, with local paths replaced by the placeholders listed in the file).

## What it lacked against a timed run

Measured from the notes and the records, not assumed:

- **One run per arm, no repeats**: no interval on any number below (the tool prints no CI for 1 pair).
- **Not alternating pairs**: job 1 ran B then S1 then S2 (20:46-21:10 UTC); job 2 ran B then K (23:11-23:27 UTC).
  K and S1 were never run back to back.
- **Not the home test machine**: different host CPU, PCIe and RAM (rented 48 vCPU EPYC 9655, 108 GB RAM; PCIe
  host-to-device 28.5 GB/s by Strata's own probe). The [test machine](../../README.md#test-machine) numbers do not
  transfer.
- **Power cap 400 W**, not the 450 W of the home benchmarks. K hit the software power cap in 53% of its samples
  (B: 12-13%, S1: 7%, S2: 5%).
- What it did have: the tool's start gate before each run (all passed), CPU contamination check (0 turns over the bound
  in both jobs), a fresh server per run, every run valid.

## Job-to-job drift

Arm B is the same binary, flags and switches in both jobs. It measured **156.4 tok/s in job 2 and 148.5 tok/s in job 1**
(warm decode), TTFT 993 vs 1,011 ms: a **~5% drift between jobs** on an unchanged setup. So compare K and S1 through
their own job's B, not directly:

| within-job ratio, warm decode | |
|---|---|
| K / B (job 2) | 220.0 / 156.4 = **1.41x** |
| S1 / B (job 1) | 202.8 / 148.5 = **1.37x** |
| S2 / B (job 1) | 144.1 / 148.5 = 0.97x |

K's raw 220.0 against S1's raw 202.8 mixes in that drift.

## Setups

Model: Qwen3.8-Flash-Next GSQ-RCO Coder IQ1_M (ISTA-DASLab). Session: one 116-turn Go coding chat that grows to
260,608 tokens (`session_go_nethttp_256k.json`), recorded history (every arm is sent the same recorded prior turns),
fixed reply lengths, temperature 0, batch 1. Driver: BoltBeam 0.3.29 `session-ab --history recorded --repeats 1
--power-cap 400`.

Engine: llama.cpp `1.0.0-dev (build 12359, commit b1b770d9)` + this repo's 1.0.0 patches 01-19 (`BUILD_01_19`). Arm K
runs a second build (`BUILD_KV`): the same source plus an **early revision of the kv-stream patch**, built on the
rental that afternoon. The published [patches/21-kv-stream.patch](../../engines/llama.cpp/1.0.0/patches/21-kv-stream.patch)
is its successor after review fixes (v6); the exact revision K ran was not saved as a file. Both binaries report the
same version string.

Every llama.cpp arm (the base environment, from `r256.env`):

```
LLAMA_MTP_SHARE_HEAD=1 LLAMA_KPOOL_INCREMENTAL=1 LLAMA_SPARSE_DIRECT=1 LLAMA_IDX_POOLED=1 LLAMA_KPOOL_INPUT_DEVICE=1
LLAMA_FATTN_VEC_SKIP=1 LLAMA_SEQ_RM_INDEXED=1 LLAMA_IDX_INPLACE=1 LLAMA_MOE_INPLACE=1 LLAMA_CKPT_PINNED=1
LLAMA_TOPK_FUSED=1 LLAMA_GRAPH_SLOTS=1
llama-server -m <IQ1_M shard 1> -c 262144 -ctk q8_0 -ctv q8_0 -fa on -ngl 99 -ub 1024 --spec-type draft-mtp
  --spec-draft-n-max 3 --spec-draft-n-ubatch 128 -bs --cache-ram 0 -np 1 -t 8 --temp 0 --no-warmup -fit off
  -ctkd q8_0 -ctvd q8_0 -lm none
```

Each arm adds:

- **B** (`BUILD_01_19`): `GGML_CUDA_EXT_KERNELS=<1.0.0/kernels/region-chain-k2560-k10240/manifest.json>
  LLAMA_CUBLAS_SHARED=1 LLAMA_RS_ONE_COPY=1 LLAMA_TOKENIZE_INCR=1 LLAMA_PLE_PREFETCH_TURN=1`,
  `-md hot-220.gguf -ncmoe 0 -ot "blk.(17|25|27|47).ffn_.*_exps=CPU" -b 1024` (4 expert layers in RAM: without
  paging, the 256k KV does not leave room for every expert on the GPU).
- **K** (`BUILD_KV`): the same switches + `LLAMA_KV_STREAM=65536`, `-md hot-220.gguf -ncmoe 0 -b 1024` (no `-ot`:
  every expert on the GPU; 65,536 of the 262,144 KV cells per attention layer in VRAM, the rest paged from pinned RAM).
  **K differs from B in two ways, not one: the paging switch and the expert placement it makes room for.** Replies K vs
  B: 17/116 identical (B computes 4 expert layers on the CPU, so rounding differs).
- **S1 / S2**: Strata engine 0.1.45 through the UnbiasedStrata front, its own packed form of the same IQ1_M weights,
  its own MTP head and expert profile. The wrapper drops the llama.cpp flags and runs:
  `--pack <its pack> --native <shard 1> --ple-gguf <shard 2> --expert-profile <its profile> --expert-cache auto
  --prefill auto --max-context 262144 --kv int8 <KV> --ple-io direct --spec 3 --mtp <its MTP head>
  --resident-budget-gib 14 --spec 4 --spec-min-p 0.5` (front: `--temp 0 --top-k 1`), with `<KV>` =
  `--kv-resident 65536` for S1 (65,536 cells per layer in VRAM, K/V in 3.09 GiB of pinned RAM, per its log) and
  `--kv-grow` for S2 (all KV in VRAM).

## Results (measured, `session-ab` output)

Warm = turns 2-116 (115 turns). Decode = server-reported generated tokens over decode time.

| | B (job 2) | K | B (job 1) | S1 | S2 |
|---|---|---|---|---|---|
| warm decode tok/s | 156.4 | **220.0** | 148.5 | **202.8** | 144.1 |
| warm TTFT ms | 993 | 935 | 1,011 | 1,184 | 1,139 |
| draft acceptance, warm | 0.795 | 0.792 | 0.795 | 0.798 | 0.800 |
| tokens generated / wanted | 59,549 / 59,549 | 59,549 / 59,549 | 59,549 / 59,549 | 41,266 / 59,549 | 45,912 / 59,549 |
| session wall s | 496.1 | 379.0 | 518.3 | 342.8 | 452.3 |
| peak GPU memory used, MiB of 32,607 | 32,400 | 32,586 | 32,400 | 32,092 | 32,380 |

Decode tok/s by depth band:

| band (turns) | B job 2 | K | B job 1 | S1 | S2 |
|---|---|---|---|---|---|
| <=66k (28) | 165.7 | 241.8 | 157.2 | 213.0 | 146.0 |
| <=133k (29) | 161.2 | 229.2 | 152.6 | 205.1 | 143.6 |
| <=195k (29) | 158.5 | 225.6 | 150.1 | 206.4 | 148.5 |
| <=262k (29) | 143.0 | 191.8 | 136.7 | 186.0 | 138.4 |

TTFT ms by band: K vs B -243 / -92 / +4 / +92 (the deepest band pays for staging the prefix from RAM); S1 vs its B
+150 / +153 / +144 / +245.

**Strata stopped early.** S1's replies reached the wanted length on 62 of 116 turns, S2's on 72; the llama.cpp arms on
116 of 116. So Strata's session walls are not comparable, and its warm decode is over fewer, shorter replies.

## Derived (not measured as such)

Computed from the per-turn records in `vs-strata.json`, client-side decode (wall minus TTFT), only on turns where K and S1
generated the same number of tokens. These pair turns across the two jobs, so the ~5% drift above applies:

- turns 2-116, 61 matched turns: K 225.1 vs S1 204.4 tok/s
- turns 80-116, 18 matched turns: K 197.8 vs S1 193.8 tok/s

## What this does not show

- No repeat, no interval, no alternating order: a later 3-pair run of kv-stream (shipped v6 revision, against a
  different, faster baseline placement) is summarised in the root README; it is not this record.
- No quality run. Replies differ between every pair of arms (S1 7/116 and S2 9/116 identical to B).
- Speed only, batch 1, one rented RTX 5090 at 400 W.
