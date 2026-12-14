import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_historical_computations_unchanged():
    manifest = json.loads((ROOT / 'tests/historical_ast_hashes.json').read_text())
    assert 'train.py:myriad_make_train_fns' in manifest
    assert 'mpc/model.py:MyriadStepByStep' in manifest
    assert 'mpc/motion_prior.py:DenseTaylorConfidenceHead' in manifest
    for key, expected in manifest.items():
        filename, name = key.split(':')
        definition = ast.parse((ROOT / filename).read_text())
        for component in name.split('.'):
            definition = next(n for n in definition.body if getattr(n, 'name', None) == component)
        normalized = ast.dump(ast.parse(ast.unparse(definition)), include_attributes=False)
        assert hashlib.sha256(normalized.encode()).hexdigest() == expected, key


def test_prior_and_conditioning_backward():
    import torch
    from mpc.motion_prior import DenseTaylorConfidenceHead
    from mpc.conditioning import FlowPokeEmbedder
    torch.manual_seed(42)
    head = DenseTaylorConfidenceHead(aux_feat_dim=8, hidden_dim=8)
    feat = torch.randn(1, 8, 4, 4)
    pos = torch.rand(1, 2, 3, 2)
    flow = torch.randn_like(pos) * 0.03
    confidence, _, dense, _ = head({'feat': feat}, pos, pos, flow)
    assert confidence.shape == (1, 2, 3, 1)
    assert dense.shape == (1, 2, 1, 4, 4)
    embed = FlowPokeEmbedder(8, aux_feature_dim=8, taylor_integration_mode='vector_film',
                            taylor_injection_location='post_query', taylor_fusion_stream='both')
    x = flow.reshape(1, 6, 2)
    xy = pos.reshape(1, 6, 2)
    query = torch.tensor([[False, False, False, True, True, True]])
    output, _ = embed(x, xy, xy, query, feat, torch.arange(6)[None],
                      taylor_conf=confidence.reshape(1, 6, 1), taylor_prior_query_strategy='constant')
    (output.square().mean() + dense.square().mean()).backward()
    assert torch.isfinite(output).all()
    assert head.out.weight.grad is not None
    assert embed.taylor_vector_film[-1].weight.grad is not None


def test_constant_query_semantics():
    import torch
    from mpc.conditioning import FlowPokeEmbedder
    embed = FlowPokeEmbedder(8, aux_feature_dim=8, taylor_integration_mode='vector_film',
                            taylor_injection_location='post_query', taylor_fusion_stream='both')
    torch.nn.init.normal_(embed.taylor_vector_film[-1].weight)
    token = torch.randn(1, 3, 16)
    query = torch.ones(1, 3, dtype=torch.bool)
    low = embed._apply_taylor_integration(token, torch.zeros(1, 3, 1), query)
    high = embed._apply_taylor_integration(token, torch.ones(1, 3, 1), query)
    torch.testing.assert_close(low, high, rtol=0, atol=0)


def load_tests(loader, tests, pattern):
    import unittest
    return unittest.TestSuite(unittest.FunctionTestCase(value) for name, value in globals().items()
                              if name.startswith("test_") and callable(value))
