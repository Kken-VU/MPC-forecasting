import json
from pathlib import Path
import unittest
import tempfile
from mpc.checkpoint_config import load_config, validate_model_config, validate_weight_config

ROOT = Path(__file__).resolve().parents[1]


def test_missing_config_fails():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with unittest.TestCase().assertRaisesRegex(FileNotFoundError, 'Missing configuration'):
            load_config(tmp_path / 'config.json')


def test_main_and_baseline():
    for name in ['mpc_main', 'baseline']:
        validate_model_config(load_config(ROOT / 'configs' / f'{name}.json'))


def test_missing_location_and_wrong_weights_fail():
    config = load_config(ROOT / 'configs/mpc_main.json')
    with unittest.TestCase().assertRaisesRegex(ValueError, 'weights disagree'):
        validate_weight_config(config, False, False, 'motion')
    config.pop('taylor_injection_location')
    with unittest.TestCase().assertRaisesRegex(ValueError, 'taylor_injection_location'):
        validate_model_config(config)


def test_preset_and_cli_override():
    from click.testing import CliRunner
    from unittest.mock import patch
    import train
    for command in ['mpc', 'myriad']:
        with patch.object(train, '_train') as run:
            result = CliRunner().invoke(train.cli, ['--config', str(ROOT / 'configs/mpc_main.json'),
                                                  command, '--tar-base', '/unused', '--lr', '0.0001'])
        assert result.exit_code == 0, result.output + str(result.exception)
        config = run.call_args.kwargs['config_dict']
        assert config['lr'] == 0.0001
        assert config['batch_size'] == 2
        assert config['taylor_injection_location'] == 'post_query'
        assert config['taylor_prior_query_strategy'] == 'constant'


def load_tests(loader, tests, pattern):
    import unittest
    return unittest.TestSuite(unittest.FunctionTestCase(value) for name, value in globals().items()
                              if name.startswith("test_") and callable(value))
