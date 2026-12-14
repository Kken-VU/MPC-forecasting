import tempfile
from pathlib import Path
from mpc.data import TrackerShardsDataModule


def test_zero_workers():
    with tempfile.TemporaryDirectory() as tmp:

        Path(tmp, 'sample.tar').touch()
        data = TrackerShardsDataModule(tmp, batch_size=1, num_workers=0,
                                     train={'shards': None, 'shuffle': 0})
        loader = data.train_dataloader()
        assert loader is not None


def test_multiple_workers():
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, 'sample.tar').touch()
        data = TrackerShardsDataModule(tmp, batch_size=1, num_workers=2,
                                     train={'shards': None, 'shuffle': 0})
        assert data.train_dataloader() is not None


def load_tests(loader, tests, pattern):
    import unittest
    return unittest.TestSuite(unittest.FunctionTestCase(value) for name, value in globals().items()
                              if name.startswith('test_') and callable(value))
