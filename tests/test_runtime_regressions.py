import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


def test_loader_casts_nonpersistent_cache():
    import torch
    import mpc.checkpoint as checkpoint

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.register_buffer('cache', torch.zeros(1, dtype=torch.bfloat16), persistent=False)

        def to(self, *args, **kwargs):

            kwargs['device'] = 'cpu'
            return super().to(**kwargs)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / 'checkpoints').mkdir()
        path = root / 'checkpoints' / 'checkpoint.pt'
        torch.save({'model': {'weight': torch.ones(1)}}, path)
        (root / 'config.json').write_text(json.dumps({
            'use_learned_taylor_confidence': False, 'use_dense_taylor_confidence': False,
            'taylor_integration_mode': 'none',
        }))
        with patch.object(checkpoint, 'MyriadStepByStep_Large', return_value=TinyModel()):
            model = checkpoint.get_model('openset', str(path), compile_mode='none')
        assert model.weight.dtype == model.cache.dtype == torch.float32
        assert not model.training
        assert not model.weight.requires_grad


def test_failed_sample_cannot_produce_partial_score():
    import pandas as pd
    import mpc.evaluation as evaluation
    with tempfile.TemporaryDirectory() as tmp, \
         patch.object(evaluation.pd, 'read_json', return_value=pd.DataFrame({'name': ['missing.mp4']})), \
         patch.object(evaluation, 'load_idx_owm', side_effect=FileNotFoundError('missing video')), \
         contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        with unittest.TestCase().assertRaisesRegex(RuntimeError, 'refusing a partial benchmark score'):
            evaluation.benchmark(data_root=tmp, dataset_name='owm', model=None,
                                 get_annotation_fn_kwargs={}, pred_fn_kwargs={}, out_path=Path(tmp))


def test_rf_head_optimizer_resume_precision():
    import torch
    from mpc.model import RFHeadDistributionOutput
    from train import prepare_training_precision

    def make_model():
        model = torch.nn.Module()
        model.distribution_head = RFHeadDistributionOutput(depth=1, denoiser_width=16, d_cond=16)
        return model

    original = make_model()

    original.distribution_head(torch.zeros(1, 1, 16, dtype=torch.bfloat16))
    optimizer = torch.optim.AdamW(original.parameters())
    for parameter in original.parameters():
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    saved_model, saved_optimizer = original.state_dict(), optimizer.state_dict()

    resumed = make_model()
    prepare_training_precision(resumed)
    resumed.load_state_dict(saved_model, strict=True)
    restored = torch.optim.AdamW(resumed.parameters())
    restored.load_state_dict(saved_optimizer)
    resumed.distribution_head(torch.zeros(1, 1, 16, dtype=torch.bfloat16))
    for parameter in resumed.parameters():
        parameter.grad = torch.ones_like(parameter)
        assert restored.state[parameter]['exp_avg'].dtype == parameter.dtype
    restored.step()
    assert all(torch.isfinite(parameter).all() for parameter in resumed.parameters())


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(value) for name, value in globals().items()
                              if name.startswith('test_') and callable(value))
