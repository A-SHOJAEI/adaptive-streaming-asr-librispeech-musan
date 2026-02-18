from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .data.dataset import ASRDataset, NoiseCurriculumConfig, build_collate_fn
from .metrics import BootstrapResult, UtteranceScore, aggregate_wer, paired_bootstrap_wer_delta, word_error_counts
from .model.streaming_conformer import ModelConfig, StreamingConformerCTC, TorchScriptExportWrapper
from .model.tokenizer import CharTokenizer

logger = logging.getLogger(__name__)


def _select_device(config: dict) -> torch.device:
    requested = str(config["run"].get("device", "auto"))
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda:0")
    if requested == "auto" and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def _build_model(config: dict, tokenizer: CharTokenizer, experiment_cfg: dict) -> StreamingConformerCTC:
    features_cfg = config["features"]
    model_cfg = config["model"]
    cfg = ModelConfig(
        sample_rate=int(features_cfg["sample_rate"]),
        n_fft=int(features_cfg["n_fft"]),
        win_length=int(features_cfg["win_length"]),
        hop_length=int(features_cfg["hop_length"]),
        n_mels=int(features_cfg["n_mels"]),
        d_model=int(model_cfg["d_model"]),
        num_layers=int(model_cfg["num_layers"]),
        num_heads=int(model_cfg["num_heads"]),
        ff_multiplier=int(model_cfg["ff_multiplier"]),
        dropout=float(model_cfg["dropout"]),
        left_context_frames=int(model_cfg["left_context_frames"]),
        lookahead_buckets_ms=[int(v) for v in model_cfg["lookahead_buckets_ms"]],
        chunk_ms=int(model_cfg["chunk_ms"]),
    )
    return StreamingConformerCTC(
        config=cfg,
        vocab_size=tokenizer.vocab_size,
        use_adaptive_policy=bool(experiment_cfg["use_adaptive_policy"]),
    )


def _decode_batch(log_probs: torch.Tensor, output_lengths: torch.Tensor, tokenizer: CharTokenizer) -> list[str]:
    predictions = torch.argmax(log_probs, dim=-1)
    decoded = []
    for idx in range(predictions.size(0)):
        token_ids = predictions[idx, : int(output_lengths[idx])].tolist()
        decoded.append(tokenizer.decode_ctc(token_ids))
    return decoded


def _evaluate_split(
    model: StreamingConformerCTC,
    dataset: ASRDataset,
    tokenizer: CharTokenizer,
    config: dict,
    experiment_cfg: dict,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, UtteranceScore]]:
    loader = DataLoader(
        dataset,
        batch_size=int(config["eval"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["eval"]["num_workers"]),
        collate_fn=build_collate_fn(),
        pin_memory=torch.cuda.is_available(),
    )

    model.eval()
    sample_rate = int(config["data"]["sample_rate"])
    fixed_lookahead_ms = int(experiment_cfg["fixed_lookahead_ms"])

    utterance_scores: dict[str, UtteranceScore] = {}
    latencies_ms: list[float] = []
    rtfs: list[float] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for batch in loader:
            waveforms = batch["waveforms"].to(device)
            waveform_lengths = batch["waveform_lengths"].to(device)
            snr_db = batch["snr_db"].to(device)

            start = time.perf_counter()
            log_probs, output_lengths, expected_lookahead, _, _ = model(
                waveforms=waveforms,
                waveform_lengths=waveform_lengths,
                snr_db=snr_db,
                fixed_lookahead_ms=fixed_lookahead_ms,
                apply_specaugment=False,
                specaugment_cfg=config["features"]["specaugment"],
            )
            elapsed = time.perf_counter() - start

            hypotheses = _decode_batch(log_probs, output_lengths, tokenizer)
            batch_size = len(hypotheses)
            audio_seconds = float(waveform_lengths.sum().item()) / float(sample_rate)
            batch_rtf = elapsed / max(audio_seconds, 1e-8)
            per_utt_compute_ms = (elapsed * 1000.0) / max(batch_size, 1)
            end_to_end_latency_ms = float(expected_lookahead.item()) + per_utt_compute_ms

            for utt_id, ref, hyp in zip(batch["utterance_ids"], batch["references"], hypotheses):
                errors, words = word_error_counts(ref, hyp)
                utterance_scores[utt_id] = UtteranceScore(utterance_id=utt_id, errors=errors, words=words)
                latencies_ms.append(end_to_end_latency_ms)
                rtfs.append(batch_rtf)

    all_scores = list(utterance_scores.values())
    wer = aggregate_wer(all_scores)
    lat_tensor = torch.tensor(latencies_ms, dtype=torch.float32) if latencies_ms else torch.tensor([0.0])
    rtf_tensor = torch.tensor(rtfs, dtype=torch.float32) if rtfs else torch.tensor([0.0])

    peak_gpu_memory_mb = 0.0
    if device.type == "cuda":
        peak_gpu_memory_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))

    summary = {
        "wer": float(wer),
        "num_utterances": len(all_scores),
        "latency_ms_p50": float(torch.quantile(lat_tensor, 0.50).item()),
        "latency_ms_p95": float(torch.quantile(lat_tensor, 0.95).item()),
        "rtf_mean": float(rtf_tensor.mean().item()),
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
    }
    return summary, utterance_scores


def _torchscript_export_smoke_test(
    model: StreamingConformerCTC,
    config: dict,
    experiment_cfg: dict,
    experiment_name: str,
    device: torch.device,
) -> dict[str, Any]:
    exports_dir = config["resolved_paths"]["exports_dir"]
    exports_dir.mkdir(parents=True, exist_ok=True)
    export_path = exports_dir / f"{experiment_name}.ts"

    wrapper = TorchScriptExportWrapper(
        model=model,
        fixed_lookahead_ms=int(experiment_cfg["fixed_lookahead_ms"]),
        specaugment_cfg=config["features"]["specaugment"],
    ).to(device)
    wrapper.eval()

    dummy_wave = torch.zeros(1, int(config["data"]["sample_rate"]), device=device)
    dummy_len = torch.tensor([dummy_wave.shape[1]], dtype=torch.long, device=device)
    dummy_snr = torch.tensor([20.0], dtype=torch.float32, device=device)

    try:
        traced = torch.jit.trace(
            wrapper,
            (dummy_wave, dummy_len, dummy_snr),
            strict=False,
            check_trace=False,
        )
        traced.save(str(export_path))
        return {"success": True, "path": str(export_path.resolve()), "error": None}
    except Exception as exc:  # noqa: BLE001
        logger.warning("TorchScript export failed for %s: %s", experiment_name, exc)
        return {"success": False, "path": str(export_path.resolve()), "error": str(exc)}


def evaluate_experiments(config: dict) -> dict[str, Any]:
    tokenizer = CharTokenizer()
    manifests_dir = config["resolved_paths"]["manifests_dir"]
    checkpoints_root = config["resolved_paths"]["checkpoints_dir"]
    results_path = config["resolved_paths"]["artifacts_root"] / "results.json"

    device = _select_device(config)
    logger.info("Running evaluation on device: %s", device)

    experiments = [str(x) for x in config["run"]["experiments"]]
    eval_splits = [str(x) for x in config["eval"]["splits"]]

    overall: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "experiments": {},
        "comparisons": {},
    }

    utterance_cache: dict[str, dict[str, dict[str, UtteranceScore]]] = {}

    for experiment_name in experiments:
        experiment_cfg = config["experiments"][experiment_name]
        checkpoint_path = checkpoints_root / experiment_name / "best.pt"
        if not checkpoint_path.exists():
            logger.warning("Checkpoint missing for %s at %s; skipping", experiment_name, checkpoint_path)
            continue

        model = _build_model(config, tokenizer, experiment_cfg).to(device)
        payload = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(payload["model_state"], strict=True)

        exp_result: dict[str, Any] = {
            "description": experiment_cfg["description"],
            "checkpoint": str(checkpoint_path.resolve()),
            "splits": {},
        }
        utterance_cache[experiment_name] = {}

        for split in eval_splits:
            manifest_path = manifests_dir / f"{split}.jsonl"
            if not manifest_path.exists():
                logger.warning("Manifest missing for split %s; skipping", split)
                continue

            dataset = ASRDataset(
                manifest_path=manifest_path,
                tokenizer=tokenizer,
                sample_rate=int(config["data"]["sample_rate"]),
                train=False,
                noise_files=None,
                noise_curriculum=NoiseCurriculumConfig(enabled=False, seed=0),
            )

            split_summary, utterance_scores = _evaluate_split(
                model=model,
                dataset=dataset,
                tokenizer=tokenizer,
                config=config,
                experiment_cfg=experiment_cfg,
                device=device,
            )
            exp_result["splits"][split] = split_summary
            utterance_cache[experiment_name][split] = utterance_scores

        noisy_splits = [
            s
            for s in exp_result["splits"].keys()
            if s.startswith("test-clean-noisy-") or s.startswith("test-other-noisy-")
        ]
        if noisy_splits:
            exp_result["macro_noisy_wer"] = float(
                sum(exp_result["splits"][s]["wer"] for s in noisy_splits) / len(noisy_splits)
            )
        else:
            exp_result["macro_noisy_wer"] = None

        exp_result["torchscript_export"] = _torchscript_export_smoke_test(
            model=model,
            config=config,
            experiment_cfg=experiment_cfg,
            experiment_name=experiment_name,
            device=device,
        )

        overall["experiments"][experiment_name] = exp_result

    baseline_name = "baseline_fixed_lookahead"
    proposed_name = "proposed_snr_adaptive"

    if baseline_name in utterance_cache and proposed_name in utterance_cache:
        comparison: dict[str, Any] = {}
        for split in eval_splits:
            base_split = utterance_cache[baseline_name].get(split)
            prop_split = utterance_cache[proposed_name].get(split)
            if not base_split or not prop_split:
                continue

            bootstrap: BootstrapResult = paired_bootstrap_wer_delta(
                baseline=base_split,
                proposed=prop_split,
                num_samples=int(config["eval"]["bootstrap_samples"]),
                seed=int(config["run"]["seed"]),
            )
            comparison[split] = {
                "delta_wer_mean": bootstrap.delta_mean,
                "delta_wer_ci95": [bootstrap.ci_low, bootstrap.ci_high],
            }

        overall["comparisons"]["baseline_vs_proposed"] = comparison

    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(overall, handle, indent=2)
    logger.info("Evaluation results written to %s", results_path)

    return overall
