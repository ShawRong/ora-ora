# Contributing to Ora-Ora

Use Python 3.12 or newer in a Git checkout. The CPU tests need no GPU or model weights.

```bash
python3 -m pip install -e ".[dev,serve]"
python3 -m pytest -q
```

Check both profiles without starting servers.

```bash
ora-ora doctor
ora-ora serve --profile ordinary --config configs/pair_2gpu_mixed_nvfp4_fp8.yaml --dry-run
ora-ora serve --profile ordinary --config configs/pair_2gpu_mixed_nvfp4_fp8.yaml --no-temporal-repeat --dry-run
ora-ora serve --profile oh-my-gah --config configs/pair_2gpu_mixed_nvfp4_fp8.yaml --dry-run
```

## Pull requests

- Explain the change and include a test that exercises it.
- Keep approximate kernels and learned drafters opt-in. Test `ordinary` W8A16 with default TemporalRepeat and with speculation explicitly disabled.
- For kernel changes, report the hardware, numerical parity, and latency with and without CUDA Graphs.
- Exclude credentials, local paths, model weights, recordings and logs.

Contributions are licensed under the [Apache License 2.0](LICENSE).
