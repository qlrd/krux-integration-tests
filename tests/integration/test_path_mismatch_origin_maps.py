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
test_path_mismatch_origin_maps.py

    summary:
        Reproduce selfcustody/krux#1020 on regtest. Krux, loaded with the
        taproot account ``m/86h/1h/0h``, is handed a PSBT that Core built for
        account ``m/86h/1h/5h`` of the same seed.

        When the key origin is in ``taproot_bip32_derivations`` (what Core writes)
        Krux warns "Path mismatch".

        When a coordinator moves that origin to ``bip32_derivations``, embit
        still signs from it, Core accepts the signature, and Krux before #1020
        shows no warning.

    targets:
        - 2 bitcoin-core nodes on regtest: ``core`` (hot wallet: mines and
          funds) and the coordinator (watch-only ``alice`` account 0 and
          ``alice-5`` account 5, both ``tr()``)
        - 1 krux signer (``alice``, account 0): ``krux.wallet`` + ``krux.pages``

    strategy:
        - Core's PSBT as is, origin in the taproot map (Krux warns)
        - Krux signs, Core finalizes and accepts, and the warning is asserted
        (xfail until vendor/krux includes #1020)

Run the whole module: its ordered tests share the bornal lab and ``state``::

    git -C vendor/krux fetch pull/1020/head
    git -C vendor/krux fetch FETCH_HEAD
    pytest --build-bitcoin latest --wallet tests/integration/test_path_mismatch_origin_maps.py
"""

from functools import partial

from pytest import fixture

from bornal.plugins.bitcoind import UNSPENDABLE_ADDRESS
from bornal.testing import (
    COINBASE_MATURITY,
    assert_finalized,
    assert_mempool_accepts,
    connect_p2p,
    generate_to_address,
    get_new_address,
    sync_blocks,
)

from embit.psbt import PSBT

from krux.key import P2TR

from tools import TEST_DATA, Minikrux, SinglesigTest

ALICE = "alice"
ALICE_5 = "alice-5"
TDATA = TEST_DATA()
OTHER_ACCOUNT = "m/86h/1h/5h"


@fixture(scope="module")
def test_factory():
    return partial(SinglesigTest, script_type=P2TR)


def _origins_to_bip32_map(psbt: str) -> str:
    tx = PSBT.from_string(psbt)
    for inp in tx.inputs:
        for pub, (_leafs, origin) in list(inp.taproot_bip32_derivations.items()):
            inp.bip32_derivations[pub] = origin
        inp.taproot_bip32_derivations.clear()
    return tx.to_string()


def _warned(minikrux_signer) -> bool:
    return any("Path mismatch" in s for s in minikrux_signer.screens())


def test_000_setup(core, coordinator):
    connect_p2p(core, coordinator.backend)
    generate_to_address(
        core, get_new_address(core, "coinbase", "legacy"), COINBASE_MATURITY + 1
    )
    sync_blocks(core, coordinator.backend)
    assert coordinator.wallets == [ALICE, "bob"]


def test_001_import_other_account(coordinator, minikrux):
    alice = minikrux(ALICE)
    assert alice.wallet.key.derivation == "m/86h/1h/0h"
    other = Minikrux.load_wallet(
        alice.wallet.key.mnemonic, script=P2TR, account_index=5
    )
    assert other.wallet.key.derivation == OTHER_ACCOUNT
    coordinator.import_watchonly_wallets([ALICE_5], [{"desc": other.get_descriptor()}])
    assert ALICE_5 in coordinator.backend.client.list_wallets()


def test_002_fund_other_account(core, coordinator, state, to_btc):
    wallet = coordinator.get_wallet(ALICE_5)
    address = wallet.backend.client.get_new_address("", "bech32m")
    core.client.call("sendtoaddress", address, to_btc(TDATA.FUNDING_SATS))
    generate_to_address(core, UNSPENDABLE_ADDRESS, 1)
    sync_blocks(core, coordinator.backend)

    psbt = wallet.funded_psbt_v0(
        [], [{UNSPENDABLE_ADDRESS: to_btc(TDATA.PAYMENT_SATS)}], {}
    )
    (inp,) = PSBT.from_string(psbt).inputs
    ((_leafs, origin),) = inp.taproot_bip32_derivations.values()
    assert inp.is_taproot
    assert not inp.bip32_derivations
    assert origin.derivation[:3] == [
        0x80000056,  # 86h
        0x80000001,  # 1h
        0x80000005,  # 5h
    ]
    state["psbt"] = psbt


def test_003_taproot_map_warns(minikrux, state):
    alice = minikrux(ALICE)
    alice.sign_psbt(state["psbt"])
    assert _warned(alice)
    assert any(s.endswith("PSBT: " + OTHER_ACCOUNT) for s in alice.screens())


def test_004_bip32_map_is_signed_and_accepted_on_core(coordinator, minikrux, state):
    alice = minikrux(ALICE)
    moved = _origins_to_bip32_map(state["psbt"])
    signed = alice.sign_psbt(moved)
    state["warned_bip32_map"] = _warned(alice)

    hextx = assert_finalized(coordinator.backend, signed)
    assert_mempool_accepts(coordinator.backend, hextx)


# @mark.xfail(
#     strict=True,
#     reason="selfcustody/krux#1020 `fix: check key paths in both PSBT origin maps`",
# )
def test_005_bip32_map_warns(state):
    assert state["warned_bip32_map"]
