"""Replay loss adapters used by the distilled-vs-real benchmark.

These adapters retain MACIL's backbone and optimizer so changing
``replay_data_source`` isolates the effect of the replay samples.  Their core
objectives follow ER-ACE, DER++, and CLS-ER; see README.md for the exact
compatibility notes introduced by the fixed distilled replay set.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import torch
from torch import nn
from torch.nn import functional as F


SUPPORTED_REPLAY_ALGORITHMS = {'none', 'macil', 'er', 'er_ace', 'derpp', 'clser'}


def normalize_replay_algorithm(name: str) -> str:
    value = str(name or 'macil').strip().lower().replace('-', '_').replace('++', 'pp')
    aliases = {
        'no_replay': 'none',
        'off': 'none',
        'erace': 'er_ace',
        'der': 'derpp',
        'der_pp': 'derpp',
        'cls_er': 'clser',
    }
    value = aliases.get(value, value)
    if value not in SUPPORTED_REPLAY_ALGORITHMS:
        raise ValueError(
            f'Unsupported replay_algorithm {name!r}; choose from {sorted(SUPPORTED_REPLAY_ALGORITHMS)}'
        )
    return value


@dataclass
class ReplayLossResult:
    loss: torch.Tensor
    label_loss: torch.Tensor
    consistency_loss: torch.Tensor


class _GlobalInterface(nn.Module):
    def __init__(self, network: nn.Module):
        super().__init__()
        self.network = network

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network.interface(images)


class ReplayAlgorithmAdapter:
    """Compute method-specific replay objectives without owning replay data."""

    def __init__(self, algorithm: str, args: Dict):
        self.algorithm = normalize_replay_algorithm(algorithm)
        self.label_weight = float(args.get('distilled_replay_loss_weight', 1.0))
        self.der_alpha = float(args.get('replay_der_alpha', args.get('distilled_replay_kd_weight', 0.5)))
        self.der_beta = float(args.get('replay_der_beta', self.label_weight))
        self.clser_reg_weight = float(args.get('replay_clser_reg_weight', 0.1))
        self.plastic_update_freq = float(args.get('replay_clser_plastic_update_freq', 0.9))
        self.plastic_alpha = float(args.get('replay_clser_plastic_alpha', 0.999))
        self.stable_update_freq = float(args.get('replay_clser_stable_update_freq', 0.7))
        self.stable_alpha = float(args.get('replay_clser_stable_alpha', 0.999))
        self.global_step = 0
        self.plastic_state: Dict[str, torch.Tensor] = {}
        self.stable_state: Dict[str, torch.Tensor] = {}

    @property
    def uses_ema(self) -> bool:
        return self.algorithm == 'clser'

    def sync_ema(self, network: nn.Module) -> None:
        if not self.uses_ema:
            return
        for name, parameter in network.named_parameters():
            if parameter.requires_grad and name not in self.plastic_state:
                snapshot = parameter.detach().clone()
                self.plastic_state[name] = snapshot
                self.stable_state[name] = snapshot.clone()

    def _ema_logits(self, network: nn.Module, images: torch.Tensor, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        wrapper = _GlobalInterface(network)
        overrides = {f'network.{name}': value for name, value in state.items()}
        try:
            from torch.func import functional_call
            return functional_call(wrapper, overrides, (images,), strict=False)
        except ImportError:  # torch 1.13 compatibility
            from torch.nn.utils.stateless import functional_call
            return functional_call(wrapper, overrides, (images,), strict=False)

    def compute(
        self,
        network: nn.Module,
        replay_inputs: torch.Tensor,
        replay_logits: torch.Tensor,
        replay_targets: torch.Tensor,
        classification_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        known_classes: int,
        old_logits: Optional[torch.Tensor] = None,
    ) -> ReplayLossResult:
        zero = replay_logits.sum() * 0.0
        if self.algorithm in {'none', 'macil'}:
            return ReplayLossResult(zero, zero, zero)

        label_loss = classification_loss(replay_logits, replay_targets)
        consistency_loss = zero

        if self.algorithm == 'derpp':
            if old_logits is None:
                raise ValueError('DER++ requires frozen previous-model logits for distilled replay')
            student_old_logits = replay_logits[:, :known_classes]
            if student_old_logits.shape != old_logits.shape:
                raise ValueError(
                    f'DER++ logit shape mismatch: student={tuple(student_old_logits.shape)}, '
                    f'teacher={tuple(old_logits.shape)}'
                )
            consistency_loss = F.mse_loss(student_old_logits, old_logits.detach())
            total = self.der_beta * label_loss + self.der_alpha * consistency_loss
        elif self.algorithm == 'clser':
            self.sync_ema(network)
            with torch.no_grad():
                stable_logits = self._ema_logits(network, replay_inputs, self.stable_state)
                plastic_logits = self._ema_logits(network, replay_inputs, self.plastic_state)
                stable_prob = F.softmax(stable_logits, dim=1)
                plastic_prob = F.softmax(plastic_logits, dim=1)
                row = torch.arange(replay_targets.numel(), device=replay_targets.device)
                choose_stable = stable_prob[row, replay_targets] > plastic_prob[row, replay_targets]
                teacher_logits = torch.where(choose_stable.unsqueeze(1), stable_logits, plastic_logits)
            consistency_loss = F.mse_loss(replay_logits, teacher_logits.detach())
            total = self.label_weight * label_loss + self.clser_reg_weight * consistency_loss
        else:  # ER and ER-ACE use supervised label replay.
            total = self.label_weight * label_loss

        return ReplayLossResult(total, label_loss, consistency_loss)

    @torch.no_grad()
    def update_after_step(self, network: nn.Module) -> None:
        if not self.uses_ema:
            return
        self.sync_ema(network)
        self.global_step += 1
        if torch.rand(1).item() < self.plastic_update_freq:
            alpha = min(1.0 - 1.0 / (self.global_step + 1), self.plastic_alpha)
            self._update_state(network, self.plastic_state, alpha)
        if torch.rand(1).item() < self.stable_update_freq:
            alpha = min(1.0 - 1.0 / (self.global_step + 1), self.stable_alpha)
            self._update_state(network, self.stable_state, alpha)

    @staticmethod
    def _update_state(network: nn.Module, state: Dict[str, torch.Tensor], alpha: float) -> None:
        for name, parameter in network.named_parameters():
            if name in state:
                state[name].mul_(alpha).add_(parameter.detach(), alpha=1.0 - alpha)
