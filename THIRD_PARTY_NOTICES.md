# Third-Party Notices

ORA-ORA does not bundle upstream model weights, SGLang source trees, or
proprietary CUDA binaries. When deployed on GPU hosts, ORA-ORA interacts
with the following externally installed open-source projects and checkpoints:

| Component | Upstream Repository / Hub | License | Usage Boundary |
|---|---|---|---|
| **Amazon-FAR Ora** | `https://github.com/amazon-far/Ora` | Apache-2.0 (see upstream `NOTICE` and `THIRD_PARTY_LICENSES`) | External serving runtime (`serving/sglang/serve.py`) and public checkpoints (`Amazon-FAR/Ora-FP8`, `Ora-NVFP4`, `Ora-DFlash2-FP8`, `Ora-DFlash2-NVFP4`) |
| **SGLang** | `https://github.com/sgl-project/sglang` | Apache-2.0 | External LLM/VLA inference engine required by upstream Ora |
| **FlashInfer** | `https://github.com/flashinfer-ai/flashinfer` | Apache-2.0 + third-party notices | External GPU kernel library used by SGLang on `sm_120a` |

Users downloading official model checkpoints or deploying on physical robots
are solely responsible for complying with upstream model licenses and physical
safety requirements.
