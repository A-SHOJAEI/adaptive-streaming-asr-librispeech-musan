from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from .data.dataset import ASRDataset, NoiseCurriculumConfig, build_collate_fn
from .metrics import aggregate_wer, word_error_counts, UtteranceScore
from .model.streaming_conformer import ModelConfig, StreamingConformerCTC
from .model.tokenizer import CharTokenizer
from .utils.repro import seed_generator, set_global_seed, worker_seed_fn

logger = logging.getLogger(__name__)


def _select_device(config: dict, rank: int) -> torch.device:
    requested = str(config["run"].get("device", "auto"))
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device(f"cuda:{rank}")
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device(f"cuda:{rank}")
        return torch.device("cpu")
    return torch.device("cpu")


def _resolve_musan_root(config: dict) -> Path:
    data_root = config["resolved_paths"]["data_root"]
    if config["data"]["mode"] == "smoke":
        return data_root / "smoke" / "musan"
    return data_root / "raw" / "musan"


def _collect_noise_files(musan_root: Path) -> list[Path]:
    files = sorted(set(musan_root.rglob("*.wav")) | set(musan_root.rglob("*.flac")))
    return files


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
    decoded: list[str] = []
    for idx in range(predictions.size(0)):
        token_ids = predictions[idx, : int(output_lengths[idx])].tolist()
        decoded.append(tokenizer.decode_ctc(token_ids))
    return decoded


def _run_validation(
    model: StreamingConformerCTC,
    loader: DataLoader,
    tokenizer: CharTokenizer,
    device: torch.device,
    fixed_lookahead_ms: int,
    specaugment_cfg: dict,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    utterance_scores: list[UtteranceScore] = []

    with torch.no_grad():
        for batch in loader:
            waveforms = batch["waveforms"].to(device)
            waveform_lengths = batch["waveform_lengths"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            snr_db = batch["snr_db"].to(device)

            log_probs, output_lengths, _, _, _ = model(
                waveforms=waveforms,
                waveform_lengths=waveform_lengths,
                snr_db=snr_db,
                fixed_lookahead_ms=fixed_lookahead_ms,
                apply_specaugment=False,
                specaugment_cfg=specaugment_cfg,
            )

            loss = F.ctc_loss(
                log_probs.transpose(0, 1),
                targets,
                output_lengths,
                target_lengths,
                blank=tokenizer.blank_id,
                zero_infinity=True,
            )
            total_loss += float(loss.item())
            total_batches += 1

            hypotheses = _decode_batch(log_probs, output_lengths, tokenizer)
            for utt_id, ref, hyp in zip(batch["utterance_ids"], batch["references"], hypotheses):
                errors, words = word_error_counts(ref, hyp)
                utterance_scores.append(UtteranceScore(utterance_id=utt_id, errors=errors, words=words))

    avg_loss = total_loss / max(total_batches, 1)
    wer = aggregate_wer(utterance_scores)
    return avg_loss, wer


def _save_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int, step: int) -> None:
    state_dict = model.module.state_dict() if isinstance(model, DistributedDataParallel) else model.state_dict()
    payload = {
        "epoch": epoch,
        "step": step,
        "model_state": state_dict,
        "optimizer_state": optimizer.state_dict(),
    }
    torch.save(payload, path)


def _train_worker(rank: int, world_size: int, config: dict, experiment_name: str, experiment_cfg: dict) -> dict[str, Any]:
    distributed = world_size > 1
    if distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29517")
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    seed = int(config["run"]["seed"]) + rank
    set_global_seed(seed, deterministic=bool(config["run"]["deterministic"]))

    device = _select_device(config, rank)
    tokenizer = CharTokenizer()

    manifests_dir = config["resolved_paths"]["manifests_dir"]
    sample_rate = int(config["data"]["sample_rate"])
    musan_root = _resolve_musan_root(config)
    noise_files = _collect_noise_files(musan_root) if musan_root.exists() else []

    train_dataset = ASRDataset(
        manifest_path=manifests_dir / "train.jsonl",
        tokenizer=tokenizer,
        sample_rate=sample_rate,
        train=True,
        noise_files=noise_files,
        noise_curriculum=NoiseCurriculumConfig(
            enabled=bool(experiment_cfg["noise_curriculum"]),
            seed=seed,
        ),
    )
    dev_dataset = ASRDataset(
        manifest_path=manifests_dir / "dev-clean.jsonl",
        tokenizer=tokenizer,
        sample_rate=sample_rate,
        train=False,
        noise_files=None,
        noise_curriculum=NoiseCurriculumConfig(enabled=False, seed=seed),
    )

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if distributed else None
    dev_sampler = DistributedSampler(dev_dataset, num_replicas=world_size, rank=rank, shuffle=False) if distributed else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["train"]["batch_size"]),
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=int(config["train"]["num_workers"]),
        collate_fn=build_collate_fn(),
        worker_init_fn=worker_seed_fn(seed),
        generator=seed_generator(seed),
        pin_memory=torch.cuda.is_available(),
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=int(config["eval"]["batch_size"]),
        shuffle=False,
        sampler=dev_sampler,
        num_workers=int(config["eval"]["num_workers"]),
        collate_fn=build_collate_fn(),
        worker_init_fn=worker_seed_fn(seed),
        generator=seed_generator(seed + 1),
        pin_memory=torch.cuda.is_available(),
    )

    model = _build_model(config, tokenizer, experiment_cfg).to(device)

    if distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[rank] if device.type == "cuda" else None,
            output_device=rank if device.type == "cuda" else None,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["train"]["learning_rate"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )
    amp_enabled = bool(config["train"]["amp"]) and device.type == "cuda"
    scaler = GradScaler(enabled=amp_enabled)

    features_spec = config["features"]["specaugment"]
    fixed_lookahead_ms = int(experiment_cfg["fixed_lookahead_ms"])
    latency_weight = float(experiment_cfg["latency_penalty_weight"])
    consistency_weight = float(experiment_cfg["consistency_weight"])

    checkpoints_dir = config["resolved_paths"]["checkpoints_dir"] / experiment_name
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int]] = []

    best_dev_wer = math.inf
    global_step = 0

    max_steps = config["train"].get("max_steps_per_experiment")
    max_steps = int(max_steps) if max_steps is not None else None

    for epoch in range(int(config["train"]["epochs"])):
        if distributed and train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_dataset.set_epoch(epoch)

        model.train()
        running_loss = 0.0
        running_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            waveforms = batch["waveforms"].to(device)
            waveform_lengths = batch["waveform_lengths"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            snr_db = batch["snr_db"].to(device)

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=amp_enabled):
                log_probs, output_lengths, expected_lookahead, consistency_loss, _ = model(
                    waveforms=waveforms,
                    waveform_lengths=waveform_lengths,
                    snr_db=snr_db,
                    fixed_lookahead_ms=fixed_lookahead_ms,
                    apply_specaugment=bool(experiment_cfg["specaugment"]),
                    specaugment_cfg=features_spec,
                )
                ctc_loss = F.ctc_loss(
                    log_probs.transpose(0, 1),
                    targets,
                    output_lengths,
                    target_lengths,
                    blank=tokenizer.blank_id,
                    zero_infinity=True,
                )
                total_loss = ctc_loss + latency_weight * expected_lookahead + consistency_weight * consistency_loss

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["train"]["grad_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()

            global_step += 1
            running_loss += float(total_loss.item())
            running_batches += 1

            if rank == 0 and global_step % int(config["train"]["log_interval"]) == 0:
                logger.info(
                    "exp=%s epoch=%d step=%d train_loss=%.4f ctc=%.4f latency_ms=%.2f consistency=%.4f",
                    experiment_name,
                    epoch,
                    global_step,
                    float(total_loss.item()),
                    float(ctc_loss.item()),
                    float(expected_lookahead.item()),
                    float(consistency_loss.item()),
                )

            if max_steps is not None and global_step >= max_steps:
                break

        dev_loss, dev_wer = _run_validation(
            model=model if not isinstance(model, DistributedDataParallel) else model.module,
            loader=dev_loader,
            tokenizer=tokenizer,
            device=device,
            fixed_lookahead_ms=fixed_lookahead_ms,
            specaugment_cfg=features_spec,
        )

        if rank == 0:
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": running_loss / max(running_batches, 1),
                    "dev_loss": dev_loss,
                    "dev_wer": dev_wer,
                    "global_step": global_step,
                }
            )
            logger.info(
                "exp=%s epoch=%d train_loss=%.4f dev_loss=%.4f dev_wer=%.2f",
                experiment_name,
                epoch,
                history[-1]["train_loss"],
                dev_loss,
                dev_wer,
            )

            _save_checkpoint(checkpoints_dir / "last.pt", model, optimizer, epoch=epoch, step=global_step)
            if dev_wer < best_dev_wer:
                best_dev_wer = dev_wer
                _save_checkpoint(checkpoints_dir / "best.pt", model, optimizer, epoch=epoch, step=global_step)

        if max_steps is not None and global_step >= max_steps:
            break

    if distributed:
        dist.barrier()

    result = {
        "experiment": experiment_name,
        "history": history,
        "best_dev_wer": float(best_dev_wer if math.isfinite(best_dev_wer) else 0.0),
        "global_step": int(global_step),
    }

    if distributed:
        dist.destroy_process_group()

    return result


def _ddp_entry(rank: int, world_size: int, config: dict, experiment_name: str, experiment_cfg: dict) -> None:
    _train_worker(rank, world_size, config, experiment_name, experiment_cfg)


def train_experiments(config: dict) -> dict[str, Any]:
    results: dict[str, Any] = {}
    run_experiments = [str(x) for x in config["run"]["experiments"]]

    for experiment_name in run_experiments:
        experiment_cfg = config["experiments"][experiment_name]
        logger.info("Starting training for experiment: %s", experiment_name)

        distributed = bool(config["train"]["ddp"]) and torch.cuda.is_available() and torch.cuda.device_count() > 1
        if distributed:
            world_size = torch.cuda.device_count()
            mp.spawn(
                _ddp_entry,
                args=(world_size, config, experiment_name, experiment_cfg),
                nprocs=world_size,
                join=True,
            )
            # Rank-zero worker already wrote checkpoints; keep lightweight summary.
            results[experiment_name] = {"distributed": True}
        else:
            worker_result = _train_worker(0, 1, config, experiment_name, experiment_cfg)
            results[experiment_name] = worker_result

        metrics_dir = config["resolved_paths"]["artifacts_root"] / "train_metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        with (metrics_dir / f"{experiment_name}.json").open("w", encoding="utf-8") as handle:
            json.dump(results[experiment_name], handle, indent=2)

    summary_path = config["resolved_paths"]["artifacts_root"] / "train_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    logger.info("Training summary written to %s", summary_path)

    return results
