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
        Fund a BIP86 (P2TR key path) watch-only wallet and check if Krux's
        recipient/change/fee review is same against Core's transaction data,
        then sign and export the PSBT through Krux.

        Core should finalizes, accepts and confirms a theoritical valid
        transaction.

        Before the signature that is broadcast, negative controls hand Krux
        unsigned, malformed and tampered PSBTs. Each one of those, asserts what
        Krux does (refuses to load, refuses to sign, or signs) and what
        Core answers.

        Krux is driven through its ``Home > Sign > PSBT`` page (``Minikrux``)

    targets:
        - 2 bitcoin-core nodes on regtest: ``core`` (hot wallet: mines, funds
          and receives the payment) and the coordinator (watch-only ``alice``
          and ``bob`` wallets)
        - 2 krux signers (``alice`` and ``bob``)

    strategy:
        - uses the Trezor BIP-39 vectors as ``alice`` (abandon) and ``bob`` (legal winner)
        - load each ``tpub`` descriptor into its own watch-only wallet on the coordinator
        - ``core`` funds ``alice``. krux derives the same receive and change addresses as core
        - ``alice``'s wallet creates an unsigned psbt paying a ``core`` address, kept in ``state``
        - krux's review (summary, spend, change) matches core's amounts, down to the 0.1% fee
          display minimum and its rounding
        - unsigned psbt, wrong signer (``bob``) and a raw transaction: nothing
          is signed and core rejects
        - wrong policy (multisig, miniscript): krux refuses to load the psbt
        - path mismatch (wrong purpose, wrong network): krux reports it but
          still signs, and core accepts the signature (dry run, not broadcast)
        - missing utxo data: krux refuses to load without the spent output,
          then cannot sign until the wallet adds the key origin
        - no change output: krux reports a 50% fee and signs; core only refuses
          the fee rate
        - fabricated previous tx and outputs above inputs: krux refuses to load
        - input amount off by one satoshi: the schnorr signature commits to
          every input amount (BIP341), so core rejects it
        - non-standard sighashes: krux loads the psbt and refuses to sign
        - krux signs the valid psbt (also its v2 flags and a v0 one on core
          >= 32); core finalizes, rejects a one-satoshi tamper and broadcasts
        - the ``core`` node sees the krux tx in a block

Build the daemon and run it with the bornal's ``pytest`` plugin:

    pytest --build-bitcoin latest --wallet tests/integration/test_p2tr.py
"""

# pylint: disable=duplicate-code

from functools import partial

from pytest import fixture, mark, raises

from bornal.client import ClientError
from bornal.plugins.bitcoind import UNSPENDABLE_ADDRESS
from bornal.testing import (
    BASE_COINBASE_SUBSIDY,
    COINBASE_MATURITY,
    assert_balance_eq,
    assert_balance_ge,
    assert_block_count,
    assert_chain,
    assert_connection_count,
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

from embit.networks import NETWORKS
from embit.psbt import PSBT
from embit.transaction import Transaction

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
    assert_connection_count(core, 1)
    assert_connection_count(coordinator.backend, 1)
    assert_block_count(core, 0)
    assert_block_count(coordinator.backend, 0)


def test_002_hot_wallet(core):
    assert_wallet_info(core, "bornal-wallet")
    assert_balance_eq(core, 0)


def test_003_watchonly_wallet(coordinator):
    assert coordinator.wallets == [ALICE, BOB]
    assert sorted(coordinator.backend.client.list_wallets()) == [ALICE, BOB]


def test_004_check_wallet_core(coordinator):
    alice = coordinator.get_wallet(ALICE)
    assert_wallet_info(alice.backend, ALICE, watchonly=True)
    info = alice.backend.client.get_wallet_info()
    assert info["descriptors"] is True
    assert info["private_keys_enabled"] is False
    assert_balance_eq(alice.backend, 0)


def test_004_check_wallet_descriptors(coordinator, minikrux):
    alice = coordinator.get_wallet(ALICE)
    assert minikrux("alice").wallet.key.derivation == "m/86h/1h/0h"
    descriptors = alice.backend.client.call("listdescriptors")["descriptors"]
    assert len(descriptors) == 2
    assert {desc["internal"] for desc in descriptors} == {False, True}
    assert all(desc["desc"].startswith("tr(") for desc in descriptors)


def test_005_check_bob(coordinator):
    bob = coordinator.get_wallet(BOB)
    assert_wallet_info(bob.backend, BOB, watchonly=True)
    info = bob.backend.client.get_wallet_info()
    assert info["descriptors"] is True
    assert info["private_keys_enabled"] is False
    assert_balance_eq(bob.backend, 0)


def test_006_mine(core, coordinator):
    address = get_new_address(core, "coinbase", "bech32m")
    generate_to_address(core, address, COINBASE_MATURITY + 1)
    sync_blocks(core, coordinator.backend)
    assert_block_count(core, COINBASE_MATURITY + 1)
    assert_block_count(coordinator.backend, COINBASE_MATURITY + 1)
    assert_balance_ge(core, BASE_COINBASE_SUBSIDY)
    for name in coordinator.wallets:
        assert_balance_eq(coordinator.get_wallet(name).backend, 0)


def test_007_receive_address_first(coordinator, minikrux):
    for name in coordinator.wallets:
        core_addr = coordinator.get_wallet(name).backend.client.get_new_address(
            "", "bech32m"
        )
        krux_addr = next(minikrux(name).wallet.obtain_addresses())
        assert core_addr == krux_addr


def test_008_change_addresses(coordinator, minikrux):
    for name in coordinator.wallets:
        wallet = coordinator.get_wallet(name)
        airgap = minikrux(name)
        (internal,) = [
            d
            for d in wallet.backend.client.call("listdescriptors")["descriptors"]
            if d["internal"]
        ]
        assert internal["active"] is True
        assert internal["next"] == 0

        core_addrs = wallet.backend.client.call(
            "deriveaddresses", internal["desc"], [0, 9]
        )
        krux_addrs = [
            next(airgap.wallet.obtain_addresses(i=i, branch_index=1)) for i in range(10)
        ]
        assert core_addrs == krux_addrs

        derivation = airgap.wallet.key.derivation
        for i, addr in enumerate(krux_addrs):
            info = wallet.backend.client.get_address_info(addr)
            assert info["ismine"] is True
            assert info["ischange"] is True
            assert info["hdkeypath"].replace("'", "h") == f"{derivation}/1/{i}"


def test_009_send_to_alice(core, coordinator, minikrux, state, to_btc):
    alice = coordinator.get_wallet(ALICE)
    addr = alice.backend.client.get_new_address("", "bech32m")
    assert addr == next(minikrux("alice").wallet.obtain_addresses(i=1))

    txid = core.client.call("sendtoaddress", addr, to_btc(TDATA.FUNDING_SATS))
    assert txid in core.client.get_raw_mempool()
    assert_balance_eq(alice.backend, 0)

    state["address"] = addr
    state["txid"] = txid


def test_010_confirm(core, coordinator, state):
    generate_to_address(core, UNSPENDABLE_ADDRESS, 1)
    sync_blocks(core, coordinator.backend)
    assert_block_count(core, COINBASE_MATURITY + 2)
    assert_block_count(coordinator.backend, COINBASE_MATURITY + 2)
    assert core.client.get_raw_mempool() == []

    alice = coordinator.get_wallet(ALICE)
    assert alice.backend.client.get_transaction(state["txid"])["confirmations"] == 1
    assert_balance_eq(coordinator.get_wallet(BOB).backend, 0)


def test_011_balance(coordinator, state, to_sats):
    alice = coordinator.get_wallet(ALICE)
    addr, txid = state["address"], state["txid"]

    assert to_sats(alice.backend.client.get_balance()) == TDATA.FUNDING_SATS
    received = alice.backend.client.get_received_by_address(addr)
    assert to_sats(received) == TDATA.FUNDING_SATS
    unspent = alice.backend.client.list_unspent()
    assert [
        (u["txid"], u["address"], to_sats(u["amount"]), u["confirmations"])
        for u in unspent
    ] == [(txid, addr, TDATA.FUNDING_SATS, 1)]
