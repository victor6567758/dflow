import pytest
from dflow.config import Config


@pytest.fixture
def cfg(tmp_path):
    """Real skills and sample repo; the mock PostComment output goes to a temp dir."""
    return Config(out_dir=tmp_path / "out")
