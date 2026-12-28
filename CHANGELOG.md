# Changelog

## v0.5.0 (2026-12-28)

### Highlights
- **100% Native `policy-nvfp4 + dflash2-nvfp4` Precision:** Preserves 64 W4A4 MLPs + 88 strict W8A16 Attn/GDN + BF16 ViT + BF16 `lm_head` across both 2-GPU and 1-GPU shared deployments, with obsolete legacy FP8/W8A8 experiments removed.
- **2-GPU Full-Blood Runtime (`1× Thinker + 1× DirectActor`):**
  - `2.0×` realtime (`60 Hz` target): **`12/12 (100.0%: 8/8 canon + 4/4 puzzles)`** vs Official TRT-LLM NVFP4 `11/12 (91.7%)`; **`42.49 Hz`**, Actor P50/P95 **`49.64 / 55.04 ms`**, **`0.0 ms`** mid-episode stall, **`17.4%`** underflows vs `98.7%` (`5.7×` fewer).
  - `1.5×` realtime (`45 Hz` target): **`12/12 (100.0%: 8/8 canon + 4/4 puzzles)`** vs Official TRT-LLM NVFP4 `10/12 (83.3%)`; **`34.74 Hz`**, Actor P50/P95 **`49.82 / 54.14 ms`**, **`0.0 ms`** stall, **`10.2%`** underflows vs `98.4%` (`9.7×` fewer).
  - Across all 36 live episodes: `5,045/5,461 (92.4%)` `VisionPeer` offloads, `1` fixed CUDA graph capture (`236` prefix-invariant reuses), `0` generic fallbacks, `0` CUDA errors.
- **Lossless Thinker SM120 v2 + Bit-Exact `W4A4 M=9..16` DFlash2 Kernel:**
  - Custom SM120 `W4A4 M=9..16` dual-MMA weight-reuse kernel (**`2.47×`** on DFlash2 verify shapes, **`max_abs = 0.0`**, `0/0/0/0` `compute-sanitizer`), also wired into DFlash2 drafter `PackedLinear` layers.
  - Hardware-calibrated Thinker W8A16 crossover (`1<=m<=8` decode, `9<=m<=16 & n<=256` split decode, `m>=512 & n>=8192` prefill): live 16-turn Thinker A/B **`811.65 → 694.78 ms (-14.4%)`**, **`275.29 → 319.98 tok/s (+16.2%)`**, opening turn `t=0` **`-432.3 ms (-18.2%)`**.
- **Single-GPU Shared `1+1` + Attached `DFlashWorkerV2` (`SingleGpuDualRole`):**
  - Attached native SGLang `DFlashWorkerV2` onto the shared `TpModelWorker` (**`14.20 GiB`** boot / **`16.11 GiB`** runtime / **`20.02 GiB`** combined with MuJoCo EGL); 1-GPU Thinker jumps **`~100 → 418.3 tok/s (4.18×)`** (`11.83 ms/step`, `4.95` accepted tokens/step).
  - Live 24-ep closed-loop on 1× RTX 5090: **`1.0×`** `9/12` (`8/8` canon, TTS `30.59 → 26.79 s`, slack slices `436 → 173`); **`1.5×`** SR jumps **`7/12 → 9/12`** (`0/4 → 2/4` puzzles, `44.90 Hz` canonical, `16.83%` underflows, `-17.9%` wall sum).
- **Core Systems & Coordinator Improvements:**
  - Prefix-invariant `DirectActor` CUDA graph reuse across replans + `BoundedWaitCoordinator` idle/guard-fire triggers (`max_idle_chunks`, `guard_fire_replan_thresh`).
  - Opt-in `VisionPeer` GPU-to-GPU ViT offload + SGLang idle scheduler GIL yield fix.
  - `DirectShm` multi-episode server-scoped ring lifecycle fix.
  - Streamlined 4-config NVFP4 deployment surface (`pair_2gpu_nvfp4.yaml`, `single_gpu_shared_1plus1_nvfp4.yaml`, `single_gpu_actor_nvfp4.yaml`, `fleet_1plus2_nvfp4.yaml`).

## v0.4.0 (2026-12-27)

- **Strict Lossless `W8A16` Flagship Default + SM120 Kernels:** Matches Official `TensorRT-LLM NVFP4` **`26/30 (86.7%)`** on canonical 30-episode `1.0×` `abc-sim` at **`1.80×`** speed (`54.17 ms` Server P50, `49.71 ms` Paced `20.11 Hz`) with **`0.0 ms`** mid-episode stall and `153/153` pinned-SHM GDN transfers.
- **Zero-Copy `DirectShmClient`, `SingleGpuDualRole` & `1+2` `MultiActorHub` Fleet:** Added `0.195 ms` SHM observation transport, single-GPU shared-weight `1+1`, and `1+2` multi-robot serving (`7.13 Hz` aggregate, `14/14` snapshots).

See [docs/RESULTS.md](docs/RESULTS.md) for complete benchmarks and kernel verification details.
