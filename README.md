# Adaptive Streaming ASR with LibriSpeech and MUSAN Augmentation

An implementation of an SNR-conditioned adaptive-lookahead streaming Conformer-CTC for low-latency, noise-robust automatic speech recognition. The system dynamically adjusts its lookahead window based on estimated signal-to-noise ratio, reducing latency in clean conditions while preserving accuracy under noise.

## Architecture

- **Model**: Streaming Conformer-CTC (`src/asr_streaming/model/streaming_conformer.py`)
  - 80-dim log-mel front-end (`n_fft=400`, `hop=160`, `win=400`, 16 kHz)
  - Multi-branch depthwise convolution with lookahead buckets: `[80, 160, 320]` ms
  - Adaptive policy head that consumes per-chunk energy and normalized SNR to mix branch outputs

- **Training objective** (`src/asr_streaming/train.py`):
  - `L = CTC + lambda_latency * E[lookahead_ms] + lambda_consistency * ||p_t - p_{t-1}||^2`
  - The latency penalty encourages shorter lookahead when SNR is high; the consistency term stabilizes the policy over time

- **Evaluation** (`src/asr_streaming/evaluate.py`):
  - Greedy CTC decoding
  - WER, p50/p95 latency, mean RTF, peak GPU memory
  - Paired bootstrap WER deltas (baseline vs. proposed)
  - TorchScript export verification

## Experiments

| Name | Description |
|---|---|
| `baseline_fixed_lookahead` | Fixed 160 ms lookahead, no adaptive policy, no consistency term |
| `proposed_snr_adaptive` | Adaptive policy + latency penalty + consistency regularization |
| `ablation_remove_chunk_consistency_regularization` | Adaptive policy with consistency weight set to 0 |
| `ablation_remove_adaptive_policy_head` | No adaptive policy, fixed lookahead only |
| `ablation_remove_noise_curriculum` | Adaptive policy trained on clean speech only (no MUSAN augmentation) |

## Getting Started

### Prerequisites

- Python 3.9+
- A CUDA-capable GPU is recommended for training (CPU is supported but slow)

### Setup

```bash
# Clone
git clone https://github.com/A-SHOJAEI/adaptive-streaming-asr-librispeech-musan.git
cd adaptive-streaming-asr-librispeech-musan

# Create virtual environment and install dependencies
make setup
```

### Download Data

The pipeline automatically downloads and prepares the required datasets when run with `configs/full.yaml`:

- **LibriSpeech** (OpenSLR resource 12): `train-clean-100`, `train-clean-360`, `dev-clean`, `dev-other`, `test-clean`, `test-other`
- **MUSAN** (OpenSLR resource 17): noise corpus used for on-the-fly augmentation

Noisy evaluation manifests are generated deterministically at SNR levels of 20, 10, and 0 dB for `test-clean` and `test-other`.

### Run the Full Pipeline

```bash
make all CONFIG=configs/full.yaml
```

This runs data preparation, training, evaluation, and report generation in sequence.

You can also run individual stages:

```bash
# Data download and manifest creation
make data CONFIG=configs/full.yaml

# Train all experiments
make train CONFIG=configs/full.yaml

# Evaluate trained models
make eval CONFIG=configs/full.yaml

# Generate report
make report CONFIG=configs/full.yaml
```

Or use the CLI directly:

```bash
PYTHONPATH=src .venv/bin/python -m asr_streaming.cli data --config configs/full.yaml
PYTHONPATH=src .venv/bin/python -m asr_streaming.cli train --config configs/full.yaml
PYTHONPATH=src .venv/bin/python -m asr_streaming.cli eval --config configs/full.yaml
PYTHONPATH=src .venv/bin/python -m asr_streaming.cli report --config configs/full.yaml
```

### Quick Smoke Test

To verify the pipeline works end-to-end without downloading full datasets, use the smoke config which generates small synthetic data:

```bash
make all CONFIG=configs/smoke.yaml
```

## Configuration

Configuration files are in `configs/`:

| File | Purpose |
|---|---|
| `configs/full.yaml` | Full experiment with real LibriSpeech + MUSAN data |
| `configs/smoke.yaml` | Lightweight pipeline test with synthetic data |

Key configuration sections:

- **`data`**: Dataset paths, download URLs, and noise augmentation parameters
- **`features`**: Mel spectrogram and SpecAugment settings
- **`model`**: Conformer dimensions, number of layers/heads, lookahead bucket sizes
- **`train`**: Epochs, batch size, learning rate, gradient clipping, AMP/DDP settings
- **`eval`**: Bootstrap sample count, evaluation splits (clean + noisy at multiple SNR levels)
- **`experiments`**: Per-experiment flags controlling adaptive policy, consistency weight, noise curriculum, etc.

Reproducibility is controlled by `run.seed=1337`, deterministic mode, and a fixed noisy-eval seed (`data.noisy_eval.seed=2026`).

## Project Structure

```
configs/
  full.yaml              # Full LibriSpeech+MUSAN config
  smoke.yaml             # Smoke test config
scripts/
  bootstrap_venv.sh      # Virtual environment setup
src/asr_streaming/
  cli.py                 # Command-line interface
  config.py              # Config loading
  evaluate.py            # Evaluation and metrics
  metrics.py             # WER, latency, RTF computation
  report.py              # Report generation
  train.py               # Training loop
  model/
    streaming_conformer.py  # Conformer with adaptive policy head
    tokenizer.py            # Character tokenizer
  utils/
    logging_utils.py     # Logging setup
    repro.py             # Reproducibility helpers
Makefile
requirements.txt
README.md
```

## Limitations

- Evaluation uses greedy CTC decoding only (no LM or beam search).
- The adaptive policy is conditioned on oracle SNR metadata provided in the noisy evaluation manifests, not on a learned SNR estimator.
- Latency is measured as expected lookahead plus per-utterance compute time, not end-to-end streaming service latency.

## License

This project is provided as-is for research and educational purposes.
