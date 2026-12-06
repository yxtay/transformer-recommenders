import pytest

from xfmr_rec.datamodule import SeqDataModule, SeqDataModuleConfig


@pytest.fixture(scope="module")
def datamodule():
    config = SeqDataModuleConfig(num_workers=0, batch_size=2)
    dm = SeqDataModule(config)
    dm.prepare_data()
    dm.setup()
    return dm
