import torch
from torch import nn
from torch.nn import functional as F

from utils.replay_algorithms import ReplayAlgorithmAdapter, normalize_replay_algorithm


class TinyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(4, 3)
        self.heads = nn.ModuleList([nn.Linear(3, 2), nn.Linear(3, 2)])

    def interface(self, inputs):
        features = self.encoder(inputs)
        return torch.cat([head(features) for head in self.heads], dim=1)


def test_algorithm_aliases():
    assert normalize_replay_algorithm('DER++') == 'derpp'
    assert normalize_replay_algorithm('ER-ACE') == 'er_ace'
    assert normalize_replay_algorithm('CLS-ER') == 'clser'


def test_derpp_uses_label_and_logit_losses():
    network = TinyNetwork()
    adapter = ReplayAlgorithmAdapter('derpp', {'replay_der_alpha': 0.5, 'replay_der_beta': 1.0})
    inputs = torch.randn(5, 4)
    targets = torch.tensor([0, 1, 0, 1, 0])
    logits = network.interface(inputs)
    old_logits = logits[:, :2].detach() + 0.25
    result = adapter.compute(network, inputs, logits, targets, F.cross_entropy, 2, old_logits)
    assert result.label_loss.item() > 0
    assert result.consistency_loss.item() > 0
    assert torch.isfinite(result.loss)


def test_clser_compact_ema_runs_without_copying_full_model():
    torch.manual_seed(3)
    network = TinyNetwork()
    adapter = ReplayAlgorithmAdapter(
        'clser',
        {
            'replay_clser_plastic_update_freq': 1.0,
            'replay_clser_stable_update_freq': 1.0,
        },
    )
    adapter.sync_ema(network)
    inputs = torch.randn(4, 4)
    targets = torch.tensor([0, 1, 2, 3])
    logits = network.interface(inputs)
    result = adapter.compute(network, inputs, logits, targets, F.cross_entropy, 2)
    assert torch.isfinite(result.loss)
    adapter.update_after_step(network)
    assert adapter.global_step == 1
