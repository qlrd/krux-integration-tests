"""MicroPython shims and shared fixtures for the Krux integration tests"""

import json
import random
import sys
import time
from decimal import Decimal
from unittest.mock import MagicMock

import pytest

# Krux imports MicroPython modules at module level.
# Install stdlib stand-ins before any ``krux.*`` import
sys.modules.setdefault("urandom", random)
sys.modules.setdefault("ujson", json)
for _name in (
    "ucryptolib",
    "qrcode",
    "pyqrcode",
    "lcd",
    "machine",
    "sensor",
    "Maix",
    "fpioa_manager",
    "pmu",
):
    sys.modules.setdefault(_name, MagicMock())
time.sleep_ms = MagicMock()
time.ticks_ms = MagicMock(return_value=1)

# pylint: disable=wrong-import-position
import shared_mocks

sys.modules.setdefault("tests.shared_mocks", shared_mocks)
sys.modules.setdefault("board", shared_mocks.board_amigo())

from embit.psbt import PSBT

from tools import TEST_DATA


def pytest_configure(config):
    """Pytest marked for``core_version``"""
    config.addinivalue_line(
        "markers",
        'core_version(since="X.Y", before="X.Y"): '
        "run only on a Bitcoin Core in [since, before), skip otherwise",
    )


def _core_int(version: str) -> int:
    parts = version.split(".")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise ValueError(f'core_version marker expects "X.Y", got {version!r}')
    major, minor = map(int, parts)
    return major * 10_000 + minor * 100


@pytest.fixture(name="tdata", scope="session")
def _tdata():
    """Constants shared by the test modules (see ``tools.TEST_DATA``)"""
    return TEST_DATA()


@pytest.fixture(autouse=True)
def core_version_gate(request):
    """Skip a ``@pytest.mark.core_version`` test outside its Core range"""
    marker = request.node.get_closest_marker("core_version")
    if marker is None:
        return
    version = request.getfixturevalue("core_version")
    since, before = marker.kwargs.get("since"), marker.kwargs.get("before")
    if since is not None and version < _core_int(since):
        pytest.skip(f"needs Bitcoin Core >= {since} (running {version})")
    if before is not None and version >= _core_int(before):
        pytest.skip(f"needs Bitcoin Core < {before} (running {version})")


@pytest.fixture(scope="module")
def core_version(integration_test) -> int:
    """``getnetworkinfo`` version of the running Core (both backends share it)"""
    return integration_test.backends[0].client.call("getnetworkinfo")["version"]


@pytest.fixture
def core(integration_test):
    """Backend 0: hot ``bornal-wallet`` node that mines and funds"""
    return integration_test.backends[0]


@pytest.fixture
def state(integration_test):
    """Module-wide hand-off dict: ``address``, ``txid``, ``psbt``, ..."""
    return integration_test.state


@pytest.fixture
def coordinator(integration_test):
    """Backend 1 at node level; ``get_wallet(name)`` for one watch-only wallet"""
    return integration_test.coordinator


@pytest.fixture
def minikrux(integration_test):
    """``minikrux(name) -> Minikrux`` for one airgap signer"""

    def _wrapper(name: str):
        return integration_test.signers[name]

    return _wrapper


# PSBT, amount and text helpers
#
# Below this line some fixtures that could be used without importing embit
# or ``decimal`` again: conversions and text normalisation for assertions.
# -------------------------------------------------------------------------
@pytest.fixture
def rawtx_from_psbt():
    """hex of the transaction ``psbt`` carries, unsigned"""

    def _wrapper(psbt: str) -> str:
        return PSBT.from_string(psbt).tx.serialize().hex()

    return _wrapper


@pytest.fixture
def to_sats(tdata):
    """integer satoshis of a BTC amount decoded from Core"""

    def _wrapper(value) -> int:
        amount = Decimal(str(value)) * tdata.SATOSHIS
        if not amount.is_finite():
            raise ValueError(f"Invalid amount: {value}")

        if amount != amount.to_integral_value():
            raise ValueError(f"Not integral value: {amount}")
        return int(amount)

    return _wrapper


@pytest.fixture
def to_btc(tdata):
    """BTC ``float`` for a Core RPC amount argument"""

    def _wrapper(value: int) -> float:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"Expected integer satoshis: {value!r}")
        return float(Decimal(value) / tdata.SATOSHIS)

    return _wrapper


@pytest.fixture(name="to_formatted_btc")
def _to_formatted_btc(tdata):
    """Krux's review amount (``₿N.NNNNNNNN``) from integer sats"""

    def _wrapper(value: int) -> str:
        return f"₿{value // tdata.SATOSHIS}.{value % tdata.SATOSHIS:08d}"

    return _wrapper


@pytest.fixture
def to_full_summary(to_formatted_btc):
    """Krux's review summary"""

    def _wrapper(input_sats, payment_sats, change_sats, percent, vbytes=141):
        fee_sats = input_sats - payment_sats - change_sats
        satvb = Decimal(fee_sats) / vbytes
        return (
            f"Inputs(1):{to_formatted_btc(input_sats)}"
            f"Spend(1):{to_formatted_btc(payment_sats)}"
            f"Self-transferorChange(1):{to_formatted_btc(change_sats)}"
            f"Fee:{to_formatted_btc(fee_sats)}({percent}%)~{satvb:.1f}sat/vB"
        )

    return _wrapper


@pytest.fixture
def compact_text():
    """drop layout whitespace, keep labels and digits"""

    def _wrapper(text: str) -> str:
        return "".join(text.split())

    return _wrapper


@pytest.fixture
def unsigned_tx(tdata):
    """unsigned tx of a ``decodepsbt`` result (for before and after core v32)"""

    def _wrapper(decoded: dict) -> dict:
        # PSBT v0
        if decoded["psbt_version"] == 0:
            return decoded["tx"]
        if decoded["psbt_version"] != 2:
            raise ValueError(f"Unknown PSBT version: {decoded['psbt_version']}")

        # PSBTv2
        for inp in decoded["inputs"]:
            if "time_locktime" in inp or "height_locktime" in inp:
                raise NotImplementedError("PSBTv2 input requires a locktime")

        return {
            "version": decoded["tx_version"],
            # BIP 370: an omitted PSBT_GLOBAL_FALLBACK_LOCKTIME is 0
            "locktime": decoded.get("fallback_locktime", 0),
            "vin": [
                {
                    "txid": inp["previous_txid"],
                    "vout": inp["previous_vout"],
                    # BIP 370: an omitted PSBT_IN_SEQUENCE is final
                    "sequence": inp.get("sequence", tdata.SEQUENCE_FINAL),
                }
                for inp in decoded["inputs"]
            ],
            "vout": [
                {"value": out["amount"], "n": n, "scriptPubKey": out["script"]}
                for n, out in enumerate(decoded["outputs"])
            ],
        }

    return _wrapper
