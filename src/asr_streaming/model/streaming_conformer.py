from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


@dataclass
class ModelConfig:
    sample_rate: int
    n_fft: int
    win_length: int
    hop_length: int
    n_mels: int
    d_model: int
    num_layers: int
    num_heads: int
    ff_multiplier: int
    dropout: float
    left_context_frames: int
    lookahead_buckets_ms: list[int]
    chunk_ms: int


class LookaheadConvBranch(nn.Module):
    def __init__(self, d_model: int, lookahead_frames: int, dropout: float) -> None:
        super().__init__()
        kernel = max(1, lookahead_frames + 1)
        self.lookahead_frames = lookahead_frames
        self.depthwise = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel,
            groups=d_model,
            padding=0,
            bias=False,
        )
        self.pointwise = nn.Conv1d(d_model, d_model, kernel_size=1, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        x_t = x.transpose(1, 2)
        x_t = F.pad(x_t, (0, self.lookahead_frames))
        y = self.depthwise(x_t)
        y = F.silu(self.pointwise(y))
        y = self.dropout(y)
        return y.transpose(1, 2)


class StreamingConformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ff_multiplier: int,
        dropout: float,
        left_context_frames: int,
        lookahead_frames: list[int],
    ) -> None:
        super().__init__()
        self.left_context_frames = left_context_frames

        ff_hidden = d_model * ff_multiplier
        self.ffn1 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, ff_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_hidden, d_model),
            nn.Dropout(dropout),
        )
        self.self_attn_ln = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.attn_dropout = nn.Dropout(dropout)

        self.branches = nn.ModuleList(
            [LookaheadConvBranch(d_model=d_model, lookahead_frames=v, dropout=dropout) for v in lookahead_frames]
        )

        self.ffn2 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, ff_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_hidden, d_model),
            nn.Dropout(dropout),
        )
        self.final_ln = nn.LayerNorm(d_model)

    def _build_attention_mask(self, length: int, lookahead_frames: int, device: torch.device) -> torch.Tensor:
        idx = torch.arange(length, device=device)
        rel = idx.unsqueeze(0) - idx.unsqueeze(1)
        allow_future = rel <= lookahead_frames
        allow_past = rel >= -self.left_context_frames
        allowed = allow_future & allow_past
        # MultiheadAttention expects True values to be masked out.
        return ~allowed

    def _merge_branch_outputs(
        self,
        branch_outputs: list[torch.Tensor],
        policy_probs: torch.Tensor,
        chunk_frames: int,
    ) -> torch.Tensor:
        # branch_outputs: list of [B, T, D], policy_probs: [B, C, K]
        batch_size, total_frames, hidden = branch_outputs[0].shape
        output = branch_outputs[0].new_zeros((batch_size, total_frames, hidden))
        num_chunks = policy_probs.size(1)

        for chunk_idx in range(num_chunks):
            start = chunk_idx * chunk_frames
            end = min(start + chunk_frames, total_frames)
            if start >= end:
                continue
            weights = policy_probs[:, chunk_idx, :].unsqueeze(-1).unsqueeze(-1)
            stacked = torch.stack([branch[:, start:end, :] for branch in branch_outputs], dim=1)
            mixed = (stacked * weights).sum(dim=1)
            output[:, start:end, :] = mixed

        return output

    def forward(
        self,
        x: torch.Tensor,
        policy_probs: torch.Tensor,
        chunk_frames: int,
        lookahead_frames: int,
        adaptive: bool,
        fixed_bucket_idx: int,
    ) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)

        attn_mask = self._build_attention_mask(x.size(1), lookahead_frames=lookahead_frames, device=x.device)
        attn_input = self.self_attn_ln(x)
        attn_out, _ = self.self_attn(attn_input, attn_input, attn_input, attn_mask=attn_mask)
        x = x + self.attn_dropout(attn_out)

        branch_outputs = [branch(x) for branch in self.branches]
        if adaptive:
            conv_out = self._merge_branch_outputs(branch_outputs, policy_probs, chunk_frames)
        else:
            conv_out = branch_outputs[fixed_bucket_idx]
        x = x + conv_out

        x = x + 0.5 * self.ffn2(x)
        return self.final_ln(x)


class StreamingConformerCTC(nn.Module):
    def __init__(self, config: ModelConfig, vocab_size: int, use_adaptive_policy: bool) -> None:
        super().__init__()
        self.config = config
        self.use_adaptive_policy = use_adaptive_policy
        self.lookahead_buckets_ms = [int(v) for v in config.lookahead_buckets_ms]
        self.lookahead_buckets_frames = [max(1, int(ms / 10)) for ms in self.lookahead_buckets_ms]
        self.chunk_frames = max(1, int(config.chunk_ms / 10))

        self.register_buffer(
            "mel_fbanks",
            torchaudio.functional.melscale_fbanks(
                n_freqs=(config.n_fft // 2) + 1,
                f_min=0.0,
                f_max=float(config.sample_rate) / 2.0,
                n_mels=config.n_mels,
                sample_rate=config.sample_rate,
                norm="slaney",
                mel_scale="htk",
            ),
            persistent=False,
        )

        self.input_proj = nn.Linear(config.n_mels, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [
                StreamingConformerBlock(
                    d_model=config.d_model,
                    num_heads=config.num_heads,
                    ff_multiplier=config.ff_multiplier,
                    dropout=config.dropout,
                    left_context_frames=config.left_context_frames,
                    lookahead_frames=self.lookahead_buckets_frames,
                )
                for _ in range(config.num_layers)
            ]
        )

        self.policy_head = nn.Sequential(
            nn.Linear(2, config.d_model // 2),
            nn.SiLU(),
            nn.Linear(config.d_model // 2, len(self.lookahead_buckets_ms)),
        )

        self.output_ln = nn.LayerNorm(config.d_model)
        self.ctc_head = nn.Linear(config.d_model, vocab_size)

    def _feature_lengths(self, waveform_lengths: torch.Tensor) -> torch.Tensor:
        # STFT with center=False => floor((L - n_fft) / hop) + 1
        lengths = (waveform_lengths - self.config.n_fft) // self.config.hop_length + 1
        return lengths.clamp(min=1)

    def _waveforms_to_log_mel(
        self,
        waveforms: torch.Tensor,
        waveform_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if waveforms.size(1) < self.config.n_fft:
            pad = self.config.n_fft - waveforms.size(1)
            waveforms = F.pad(waveforms, (0, pad))

        window = torch.hann_window(self.config.win_length, device=waveforms.device)
        stft = torch.stft(
            waveforms,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
            window=window,
            center=False,
            return_complex=True,
        )
        power = stft.abs().pow(2.0)  # [B, F, T]
        mel = torch.matmul(power.transpose(1, 2), self.mel_fbanks.to(power.device))
        mel = mel.clamp(min=1e-8).log()
        lengths = self._feature_lengths(waveform_lengths)
        return mel, lengths

    def _compute_policy_probs(self, x: torch.Tensor, snr_db: torch.Tensor) -> torch.Tensor:
        batch_size, total_frames, _ = x.shape
        num_chunks = (total_frames + self.chunk_frames - 1) // self.chunk_frames
        snr_norm = torch.clamp(snr_db / 40.0, min=0.0, max=1.0)

        logits = []
        for chunk_idx in range(num_chunks):
            start = chunk_idx * self.chunk_frames
            end = min(start + self.chunk_frames, total_frames)
            chunk = x[:, start:end, :]
            chunk_energy = chunk.pow(2).mean(dim=(1, 2))
            policy_input = torch.stack([chunk_energy, snr_norm], dim=-1)
            logits.append(self.policy_head(policy_input).unsqueeze(1))

        logits_tensor = torch.cat(logits, dim=1)
        return torch.softmax(logits_tensor, dim=-1)

    def _apply_specaugment(self, features: torch.Tensor, spec_cfg: dict) -> torch.Tensor:
        augmented = features
        batch_size, time_steps, freq_bins = augmented.shape

        for _ in range(int(spec_cfg["time_masks"])):
            width = int(torch.randint(0, int(spec_cfg["max_time_mask"]) + 1, (1,)).item())
            if width == 0 or width >= time_steps:
                continue
            start = int(torch.randint(0, max(time_steps - width, 1), (1,)).item())
            augmented[:, start : start + width, :] = 0.0

        for _ in range(int(spec_cfg["freq_masks"])):
            width = int(torch.randint(0, int(spec_cfg["max_freq_mask"]) + 1, (1,)).item())
            if width == 0 or width >= freq_bins:
                continue
            start = int(torch.randint(0, max(freq_bins - width, 1), (1,)).item())
            augmented[:, :, start : start + width] = 0.0

        return augmented

    def forward(
        self,
        waveforms: torch.Tensor,
        waveform_lengths: torch.Tensor,
        snr_db: torch.Tensor,
        fixed_lookahead_ms: int,
        apply_specaugment: bool,
        specaugment_cfg: dict,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        features, feature_lengths = self._waveforms_to_log_mel(waveforms, waveform_lengths)
        if self.training and apply_specaugment:
            features = self._apply_specaugment(features, specaugment_cfg)

        x = self.dropout(self.input_proj(features))

        policy_probs = self._compute_policy_probs(x, snr_db)

        if self.use_adaptive_policy:
            mean_policy = policy_probs.mean(dim=(0, 1))
            expected_lookahead = (mean_policy * torch.tensor(self.lookahead_buckets_ms, device=x.device)).sum()
            dominant_bucket_idx = int(torch.argmax(mean_policy).item())
            attention_lookahead_frames = self.lookahead_buckets_frames[dominant_bucket_idx]
        else:
            fixed_bucket_idx = self.lookahead_buckets_ms.index(int(fixed_lookahead_ms))
            one_hot = torch.zeros_like(policy_probs)
            one_hot[:, :, fixed_bucket_idx] = 1.0
            policy_probs = one_hot
            expected_lookahead = torch.tensor(float(fixed_lookahead_ms), device=x.device)
            attention_lookahead_frames = self.lookahead_buckets_frames[fixed_bucket_idx]

        fixed_bucket_idx = self.lookahead_buckets_ms.index(int(fixed_lookahead_ms))

        for block in self.blocks:
            x = block(
                x,
                policy_probs=policy_probs,
                chunk_frames=self.chunk_frames,
                lookahead_frames=attention_lookahead_frames,
                adaptive=self.use_adaptive_policy,
                fixed_bucket_idx=fixed_bucket_idx,
            )

        x = self.output_ln(x)
        logits = self.ctc_head(x)
        log_probs = F.log_softmax(logits, dim=-1)

        if policy_probs.size(1) > 1:
            consistency = (policy_probs[:, 1:, :] - policy_probs[:, :-1, :]).pow(2).mean()
        else:
            consistency = torch.tensor(0.0, device=x.device)

        return log_probs, feature_lengths, expected_lookahead, consistency, policy_probs


class TorchScriptExportWrapper(nn.Module):
    def __init__(self, model: StreamingConformerCTC, fixed_lookahead_ms: int, specaugment_cfg: dict) -> None:
        super().__init__()
        self.model = model
        self.fixed_lookahead_ms = int(fixed_lookahead_ms)
        self.specaugment_cfg = specaugment_cfg

    def forward(
        self,
        waveforms: torch.Tensor,
        waveform_lengths: torch.Tensor,
        snr_db: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        log_probs, output_lengths, _, _, _ = self.model(
            waveforms=waveforms,
            waveform_lengths=waveform_lengths,
            snr_db=snr_db,
            fixed_lookahead_ms=self.fixed_lookahead_ms,
            apply_specaugment=False,
            specaugment_cfg=self.specaugment_cfg,
        )
        return log_probs, output_lengths
