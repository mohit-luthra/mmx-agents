import os
import tempfile

os.environ.setdefault("MMX_DATA_DIR", tempfile.mkdtemp(prefix="mmx_test_"))
os.environ["MMX_LLM_PROVIDER"] = "none"

import pytest  # noqa: E402

from mmx.pipeline.service import RunService  # noqa: E402


@pytest.fixture(scope="session")
def svc() -> RunService:
    return RunService()
