# The MIT License (MIT)
#
# Copyright (c) 2026 selfcustody
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to use,
# copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
# Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

"""
test_p2tr.py

    summary:
    targets:
    strategy:
Build the daemon and run it with the bornal's ``pytest`` plugin:

    pytest --build-bitcoin latest --wallet tests/integration/test_p2tr.py
"""

from functools import partial

from pytest import fixture, mark, raises
from bornal.client import ClientError
from bornal.plugins.bitcoind import UNSPENDABLE_ADDRESS
from bornal.testing import (
    BASE_COINBASE_SUBSIDY,
    COINBASE_MATURITY,
    assert_block_count,
    assert_chain,
    assert_finalized,
    assert_mempool_accepts,
    assert_mempool_rejects,
    assert_next_role,
    assert_not_finalized,
    assert_send_rawtx_accepts,
    assert_wallet_info,
    connect_p2p,
    generate_to_address,
    get_new_address,
    sync_blocks,
)

from krux.qr import FORMAT_NONE
from krux.key import (
    P2PKH,
    P2WPKH,
    P2SH,
    P2SH_P2WPKH,
    P2SH_P2WSH,
    P2WSH,
    P2TR,
    TYPE_SINGLESIG,
    TYPE_MULTISIG,
    TYPE_MINISCRIPT,
)

from tools import TEST_DATA, SinglesigTest

ALICE = "alice"
BOB = "bob"
TDATA = TEST_DATA()
VSIZE = 154
MISMATCHED = [
    (NETWORKS["regtest"], P2PKH),
    (NETWORKS["regtest"], P2SH_P2WPKH),
    (NETWORKS["regtest"], P2WPKH),
    (NETWORKS["main"], P2TR),
]
SIGHASHES = [("NONE", 0x02), ("SINGLE", 0x03), ("ALL|ANYONECANPAY", 0x81)]
FEE_CASES = [
    # (fee, outputs, displayed percent)
    (0, 1_000_000, "0.1"),
    (100, 1_000_000, "0.1"),
    (1_000, 1_000_000, "0.1"),
    (1_005, 1_000_000, "0.1"),
    (154, 153_000, "0.1"),
    (1_099, 1_000_000, "0.1"),
    (1_100, 1_000_000, "0.2"),
    (2_005, 1_000_000, "0.2"),
    (2_100, 1_000_000, "0.3"),
]


@fixture(scope="module")
def test_factory():
    return partial(SinglesigTest, script_type=P2TR)


def test_000_start(core, coordinator):
    assert_chain(core, "regtest")
    assert_chain(coordinator.backend, "regtest")
    assert_block_count(core, 0)
    assert_block_count(coordinator.backend, 0)


def test_001_init_network(core, coordinator):
    connect_p2p(core, coordinator.backend)
    assert core.client.get_connection_count() == 1
    assert coordinator.backend.client.get_connection_count() == 1
    assert_block_count(core, 0)
    assert_block_count(coordinator.backend, 0)


def test_002_hot_wallet(core):
    assert_wallet_info(core, "bornal-wallet")
    assert core.client.get_balance() == 0


def test_003_watchonly_wallet(coordinator):
    assert coordinator.wallets == [ALICE, BOB]
    assert sorted(coordinator.backend.client.list_wallets()) == [ALICE, BOB]


def test_004_check_wallet_core(coordinator):
    alice = coordinator.get_wallet(ALICE)
    assert_wallet_info(alice.backend, ALICE, watchonly=True)
    info = alice.backend.client.get_wallet_info()
    assert info["descriptors"] is True
    assert info["private_keys_enabled"] is False
    assert alice.backend.client.get_balance() == 0


def test_004_check_wallet_descriptors(coordinator, signer):
    alice = coordinator.get_wallet(ALICE)
    assert signer("alice").wallet.key.derivation == "m/86h/1h/0h"
    descriptors = alice.backend.client.call("listdescriptors")["descriptors"]
    assert len(descriptors) == 2
    assert {desc["internal"] for desc in descriptors} == {False, True}
    assert all(desc["desc"].startswith("tr(") for desc in descriptors)
