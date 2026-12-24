"""Smoke tests for the installable SecureProtocol package."""

import anyio
import pytest

import secureprotocol


def test_package_import_exposes_version() -> None:
    assert secureprotocol.__version__ == "0.1.0"
    assert "__version__" in secureprotocol.__all__
    assert "OperationRequest" in secureprotocol.__all__
    assert "SecureProtocolError" in secureprotocol.__all__


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_package_runs_in_async_context() -> None:
    await anyio.sleep(0)
    assert secureprotocol.__version__
