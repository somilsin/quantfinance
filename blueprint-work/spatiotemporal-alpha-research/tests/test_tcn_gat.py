import torch

from research.models.tcn_gat import CausalResidualBlock, TcnGat


def test_temporal_convolution_ignores_future_inputs():
    torch.manual_seed(8)
    block = CausalResidualBlock(4, 2)
    inputs = torch.randn(5, 4, 12)
    changed = inputs.clone()
    changed[:, :, 7:] *= 6
    torch.testing.assert_close(block(inputs)[:, :, :7], block(changed)[:, :, :7])


def test_graph_attention_ignores_masked_assets():
    torch.manual_seed(8)
    model = TcnGat(4)
    inputs = torch.randn(2, 5, 12, 4)
    graph = torch.eye(5, dtype=torch.bool).expand(2, -1, -1).clone()
    graph[:, 0, 1] = True
    changed = inputs.clone()
    changed[:, 3] *= 9
    torch.testing.assert_close(model(inputs, graph)[:, 0], model(changed, graph)[:, 0])
