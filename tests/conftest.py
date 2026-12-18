import os

os.environ.update(
    CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
)
import pytest

from speechci.data.fixture import generate
from speechci.data.manifest import inspect


@pytest.fixture()
def toy(tmp_path):
    data = tmp_path / "data"
    generate(data)
    return inspect(data, tiny=True)
