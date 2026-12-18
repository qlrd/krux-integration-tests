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


"""Nested SegWit P2SH-P2WSH multisig integration tests.

    summary:
        Fund an Alice/Bob 2-of-2 wallet, check each Krux review, sequentially
        sign through Core, then broadcast and confirm the exported transaction.
    targets:
        Two Core regtest nodes and three Krux signers using public BIP39 vectors.
        The coordinator has distinct Alice/Bob and Bob/Charlie watch-only wallets.
        Signers use testnet keys: Krux cannot load a multisig descriptor with a
        regtest key yet. P2SH-wrapped addresses and tpubs match on both networks;
        this does not cover native P2WSH address encoding (tb1 versus bcrt1).
    strategy:
        Check the lab, descriptors, receive/change paths and funding first.
        Reject unsigned and wrong-wallet PSBTs. After Alice signs, substitute
        the recipient: Bob must show it and Core must reject the stale signature.
        The original PSBT then completes with Bob's signature and confirms on
        both nodes, with recipient and change balances checked independently.
        Calls use Wallet/PSBTSigner directly; UI prompts are outside this module.

Run the whole module: numbered tests share a bornal lab and transaction state::

    pytest --build-bitcoin latest --wallet tests/integration/test_p2sh_p2wsh.py
"""

# Follow test_p2sh.py step by step so the two multisig labs read alike.
# pylint: disable=duplicate-code

from functools import partial

from pytest import fixture, raises

from bornal.client import ClientError
from bornal.testing import (
    COINBASE_MATURITY,
    BASE_COINBASE_SUBSIDY,
    assert_chain,
    assert_connection_count,
    assert_block_count,
    assert_wallet_info,
    assert_next_role,
    assert_send_rawtx_accepts,
    assert_finalized,
    assert_mempool_accepts,
    assert_not_finalized,
    connect_p2p,
    generate_to_address,
    get_new_address,
    sync_blocks,
)
from embit.networks import NETWORKS
from embit.psbt import PSBT
from embit.hashes import hash160
from embit import bip32
from embit.finalizer import parse_multisig
from embit.script import address_to_scriptpubkey, p2sh, p2wsh

from krux.key import P2SH_P2WSH
from krux.qr import FORMAT_NONE

from tools import (
    TEST_DATA,
    MultisigTest,
    ALICE,
    BOB,
    CHARLIE,
    ALICE_BOB,
    BOB_CHARLIE,
)

TDATA = TEST_DATA()
# Round up 10.75 vB overhead + 130.75 vB nested 2-of-2 input
# + 34-byte P2PKH recipient and 32-byte P2SH-P2WSH change outputs.
ESTIMATED_VSIZE = 208
DISPLAY_FEE_PERCENT = "0.1"


@fixture(scope="module")
def test_factory():
    """BIP48 nested SegWit multisig lab for this module."""
    return partial(MultisigTest, script_type=P2SH_P2WSH)


@fixture(name="expected_review")
def fixture_expected_review(state, to_formatted_btc):
    """Expected text shared by Alice and Bob's independent reviews."""
    return [
        f"Inputs(1):{to_formatted_btc(TDATA.FUNDING_SATS)}"
        f"Spend(1):{to_formatted_btc(TDATA.PAYMENT_SATS)}"
        f"Self-transferorChange(1):{to_formatted_btc(state['change_sats'])}"
        f"Fee:{to_formatted_btc(state['fee_sats'])}({DISPLAY_FEE_PERCENT}%)"
        f"~{state['fee_sats'] / ESTIMATED_VSIZE:.1f}sat/vB",
        f"1.Spend:{state['recipient']}{to_formatted_btc(TDATA.PAYMENT_SATS)}",
        f"1.Change:1/0{state['change']}{to_formatted_btc(state['change_sats'])}",
    ]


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
    assert core.client.get_balance() == 0


def test_003_watchonly_wallets(coordinator):
    assert coordinator.wallets == [ALICE_BOB, BOB_CHARLIE]
    assert sorted(coordinator.backend.client.list_wallets()) == [ALICE_BOB, BOB_CHARLIE]


def test_004_alice_bob_wallet(coordinator):
    wallet = coordinator.get_wallet(ALICE_BOB)
    assert_wallet_info(wallet.backend, ALICE_BOB, watchonly=True)
    assert wallet.get_wallet_info()["descriptors"] is True
    assert wallet.get_balance() == 0
    descriptors = wallet.call("listdescriptors")["descriptors"]
    assert len(descriptors) == 2
    assert {d["internal"] for d in descriptors} == {False, True}
    assert all(d["desc"].startswith("sh(wsh(sortedmulti(2,") for d in descriptors)


def test_005_bob_charlie_wallet(coordinator, signer):
    assert signer(CHARLIE).wallet.key.derivation == "m/48h/1h/0h/1h"
    wallet = coordinator.get_wallet(BOB_CHARLIE)
    assert_wallet_info(wallet.backend, BOB_CHARLIE, watchonly=True)
    assert wallet.get_wallet_info()["descriptors"] is True
    assert wallet.get_balance() == 0
    descriptors = wallet.call("listdescriptors")["descriptors"]
    assert len(descriptors) == 2
    assert {d["internal"] for d in descriptors} == {False, True}
    assert all(d["desc"].startswith("sh(wsh(sortedmulti(2,") for d in descriptors)
    receive = wallet.get_new_address("other-wallet", "p2sh-segwit")
    assert receive == next(signer(CHARLIE).wallet.obtain_addresses())
    assert receive != next(signer(ALICE).wallet.obtain_addresses())


def test_006_mine(core, coordinator, state):
    mining = get_new_address(core, "mining")
    generate_to_address(core, mining, COINBASE_MATURITY + 1)
    sync_blocks(core, coordinator.backend)
    assert_block_count(core, COINBASE_MATURITY + 1)
    assert_block_count(coordinator.backend, COINBASE_MATURITY + 1)
    assert core.client.get_balance() >= BASE_COINBASE_SUBSIDY
    assert coordinator.get_wallet(ALICE_BOB).get_balance() == 0
    assert coordinator.get_wallet(BOB_CHARLIE).get_balance() == 0
    state["mining"] = mining


def test_007_check_alice_receive_address(coordinator, signer, state):
    wallet = signer(ALICE).wallet
    assert wallet.key.derivation == "m/48h/1h/0h/1h"
    receive = coordinator.get_wallet(ALICE_BOB).get_new_address(
        "funding", "p2sh-segwit"
    )
    assert receive == next(wallet.obtain_addresses())
    state["receive"] = receive


def test_007_check_bob_receive_address(signer, state):
    wallet = signer(BOB).wallet
    assert wallet.key.derivation == "m/48h/1h/0h/1h"
    assert state["receive"] == next(wallet.obtain_addresses())


def test_008_alice_bob_change_addresses_for_alice(coordinator, signer):
    wallet = coordinator.get_wallet(ALICE_BOB)
    descriptors = wallet.call("listdescriptors")["descriptors"]
    (internal,) = [d for d in descriptors if d["internal"]]
    assert internal["active"] is True
    assert internal["next"] == 0
    expected = wallet.call("deriveaddresses", internal["desc"], [0, 9])
    assert expected == [
        next(signer(ALICE).wallet.obtain_addresses(i=i, branch_index=1))
        for i in range(10)
    ]


def test_008_alice_bob_change_addresses_for_bob(coordinator, signer):
    wallet = coordinator.get_wallet(ALICE_BOB)
    (internal,) = [
        d for d in wallet.call("listdescriptors")["descriptors"] if d["internal"]
    ]
    expected = wallet.call("deriveaddresses", internal["desc"], [0, 9])
    assert expected == [
        next(signer(BOB).wallet.obtain_addresses(i=i, branch_index=1))
        for i in range(10)
    ]


def test_008_bob_charlie_change_addresses_for_charlie(coordinator, signer):
    wallet = coordinator.get_wallet(BOB_CHARLIE)
    (internal,) = [
        d for d in wallet.call("listdescriptors")["descriptors"] if d["internal"]
    ]
    assert internal["active"] is True
    assert internal["next"] == 0
    expected = wallet.call("deriveaddresses", internal["desc"], [0, 9])
    assert expected == [
        next(signer(CHARLIE).wallet.obtain_addresses(i=i, branch_index=1))
        for i in range(10)
    ]


def test_009_send_to_alice_bob(core, coordinator, state, to_btc):
    txid = core.client.call(
        "sendtoaddress", state["receive"], to_btc(TDATA.FUNDING_SATS)
    )
    assert txid in core.client.get_raw_mempool()
    assert coordinator.get_wallet(ALICE_BOB).get_balance() == 0
    state["funding_txid"] = txid


def test_010_confirm_tx_for_alice_bob(core, coordinator, state):
    generate_to_address(core, state["mining"], 1)
    sync_blocks(core, coordinator.backend)
    assert_block_count(core, COINBASE_MATURITY + 2)
    assert_block_count(coordinator.backend, COINBASE_MATURITY + 2)
    assert core.client.get_raw_mempool() == []
    assert coordinator.backend.client.get_raw_mempool() == []
    assert (
        coordinator.get_wallet(ALICE_BOB).get_transaction(state["funding_txid"])[
            "confirmations"
        ]
        == 1
    )


def test_011_alice_bob_balance(coordinator, state, to_sats):
    wallet = coordinator.get_wallet(ALICE_BOB)
    assert to_sats(wallet.get_balance()) == TDATA.FUNDING_SATS
    (utxo,) = wallet.list_unspent()
    assert utxo["txid"] == state["funding_txid"]
    assert utxo["address"] == state["receive"]
    assert to_sats(utxo["amount"]) == TDATA.FUNDING_SATS
    assert utxo["confirmations"] == 1
    assert coordinator.get_wallet(BOB_CHARLIE).get_balance() == 0
    state["utxo"] = utxo


def test_012_create_alice_bob_to_core_psbt(core, coordinator, state, to_btc):
    alice = coordinator.get_wallet(ALICE_BOB).backend.client
    recipient = get_new_address(core, "recipient", "legacy")
    utxo = state["utxo"]
    funded = alice.wallet_create_funded_psbt(
        inputs=[{"txid": utxo["txid"], "vout": utxo["vout"]}],
        outputs=[{recipient: to_btc(TDATA.PAYMENT_SATS)}],
        options={"change_type": "p2sh-segwit", "fee_rate": 1},
    )
    unsigned = PSBT.from_string(funded["psbt"])
    (entry,) = unsigned.inputs
    assert entry.non_witness_utxo is not None
    assert entry.witness_utxo is not None
    assert entry.redeem_script is not None
    assert entry.witness_script is not None
    assert not entry.partial_sigs
    state.update(unsigned=unsigned, funded=funded, recipient=recipient)


def test_013_check_outputs(state, to_sats):
    funded = state["funded"]
    changepos = funded["changepos"]
    assert changepos in (0, 1)
    outputs = state["unsigned"].tx.vout
    assert len(outputs) == 2
    change = outputs[changepos]
    payment = outputs[1 - changepos]
    assert payment.script_pubkey.address(NETWORKS["regtest"]) == state["recipient"]
    assert payment.value == TDATA.PAYMENT_SATS
    fee_sats = TDATA.FUNDING_SATS - sum(out.value for out in outputs)
    assert fee_sats == to_sats(funded["fee"])
    state.update(
        change=change.script_pubkey.address(NETWORKS["regtest"]),
        change_sats=change.value,
        fee_sats=fee_sats,
    )


def test_013_input_derivations(signer, state):
    origins = state["unsigned"].inputs[0].bip32_derivations
    assert {pub.sec(): der.derivation for pub, der in origins.items()} == {
        signer(ALICE).get_pubkey(0, 0): bip32.parse_path("m/48h/1h/0h/1h/0/0"),
        signer(BOB).get_pubkey(0, 0): bip32.parse_path("m/48h/1h/0h/1h/0/0"),
    }
    assert {pub.sec(): der.fingerprint for pub, der in origins.items()} == {
        signer(ALICE).get_pubkey(0, 0): signer(ALICE).wallet.key.fingerprint,
        signer(BOB).get_pubkey(0, 0): signer(BOB).wallet.key.fingerprint,
    }


def test_013_nested_input_scripts(signer, state):
    (entry,) = state["unsigned"].inputs
    threshold, pubkeys = parse_multisig(entry.witness_script)
    assert threshold == 2
    assert [pub.sec() for pub in pubkeys] == sorted(
        [signer(ALICE).get_pubkey(0, 0), signer(BOB).get_pubkey(0, 0)]
    )
    assert entry.redeem_script == p2wsh(entry.witness_script)
    assert entry.witness_utxo.script_pubkey == p2sh(entry.redeem_script)
    assert entry.witness_utxo.value == TDATA.FUNDING_SATS
    assert entry.non_witness_utxo.txid().hex() == state["funding_txid"]
    assert entry.non_witness_utxo.vout[entry.vout] == entry.witness_utxo


def test_013_nested_change_scripts(signer, state):
    change = state["unsigned"].outputs[state["funded"]["changepos"]]
    threshold, pubkeys = parse_multisig(change.witness_script)
    assert threshold == 2
    assert [pub.sec() for pub in pubkeys] == sorted(
        [signer(ALICE).get_pubkey(1, 0), signer(BOB).get_pubkey(1, 0)]
    )
    assert change.redeem_script == p2wsh(change.witness_script)
    assert change.script_pubkey == p2sh(change.redeem_script)


def test_014_alice_review(signer, state, compact_text, expected_review):
    assert state["change"] == next(
        signer(ALICE).wallet.obtain_addresses(branch_index=1)
    )
    messages, _ = signer(ALICE).as_signer(state["unsigned"]).outputs()
    assert list(map(compact_text, messages)) == expected_review


def test_015_psbt_unsigned(coordinator, signer, state):
    assert_not_finalized(coordinator.backend, state["unsigned"].to_string())
    analysis = assert_next_role(
        coordinator.backend, state["unsigned"].to_string(), "signer"
    )
    (entry,) = analysis["inputs"]
    assert entry["has_utxo"] is True
    assert entry["is_final"] is False
    assert set(entry["missing"]["signatures"]) == {
        hash160(signer(ALICE).get_pubkey(0, 0)).hex(),
        hash160(signer(BOB).get_pubkey(0, 0)).hex(),
    }


def test_016_wrong_wallet(signer, state):
    with raises(ValueError, match="policy mismatch"):
        signer(CHARLIE).as_signer(state["unsigned"])


def test_016_bob_signature_alone_cannot_finalize(coordinator, signer, state):
    exported = signer(BOB).sign_psbt(state["unsigned"])
    partial_psbt = PSBT.from_string(exported)
    assert partial_psbt.tx.serialize() == state["unsigned"].tx.serialize()
    assert {pub.sec() for pub in partial_psbt.inputs[0].partial_sigs} == {
        signer(BOB).get_pubkey(0, 0)
    }
    assert_not_finalized(coordinator.backend, exported)
    assert_next_role(coordinator.backend, exported, "signer")


def test_017_sign_alice(signer, state):
    alice = signer(ALICE)
    krux = alice.as_signer(state["unsigned"])
    assert krux.policy["type"] == P2SH_P2WSH
    krux.sign()
    exported, fmt = krux.psbt_qr()
    assert fmt == FORMAT_NONE
    signed_psbt = PSBT.from_string(exported)
    assert signed_psbt.tx.serialize() == state["unsigned"].tx.serialize()
    assert (
        signed_psbt.inputs[0].redeem_script == state["unsigned"].inputs[0].redeem_script
    )
    assert (
        signed_psbt.inputs[0].witness_script
        == state["unsigned"].inputs[0].witness_script
    )
    assert {pub.sec() for pub in signed_psbt.inputs[0].partial_sigs} == {
        alice.get_pubkey(0, 0)
    }
    state["alice_partial"] = exported


def test_018_combine_alice(coordinator, signer, state):
    combined = coordinator.backend.client.call(
        "combinepsbt", [state["unsigned"].to_string(), state["alice_partial"]]
    )
    signed_psbt = PSBT.from_string(combined)
    assert signed_psbt.tx.serialize() == state["unsigned"].tx.serialize()
    assert {pub.sec() for pub in signed_psbt.inputs[0].partial_sigs} == {
        signer(ALICE).get_pubkey(0, 0)
    }
    assert_not_finalized(coordinator.backend, combined)
    state["combined"] = combined


def test_019_bob_review(signer, state, compact_text, expected_review):
    assert state["change"] == next(signer(BOB).wallet.obtain_addresses(branch_index=1))
    messages, _ = signer(BOB).as_signer(state["combined"]).outputs()
    assert list(map(compact_text, messages)) == expected_review


def test_020_tampered_recipient_after_alice(
    core, coordinator, signer, state, compact_text, to_formatted_btc
):
    tampered = PSBT.from_string(state["combined"])
    replacement = get_new_address(core, "swapped-recipient", "legacy")
    payment_index = 1 - state["funded"]["changepos"]
    tampered.outputs[payment_index].script_pubkey = address_to_scriptpubkey(replacement)
    krux = signer(BOB).as_signer(tampered)
    messages, _ = krux.outputs()
    assert (
        compact_text(messages[1])
        == f"1.Spend:{replacement}{to_formatted_btc(TDATA.PAYMENT_SATS)}"
    )
    assert state["recipient"] not in "".join(map(compact_text, messages))
    krux.sign()
    exported, fmt = krux.psbt_qr()
    assert fmt == FORMAT_NONE
    assert {pub.sec() for pub in PSBT.from_string(exported).inputs[0].partial_sigs} == {
        signer(ALICE).get_pubkey(0, 0),
        signer(BOB).get_pubkey(0, 0),
    }
    with raises(ClientError, match="different transactions"):
        coordinator.backend.client.call("combinepsbt", [state["combined"], exported])
    # Both signatures are present, but Alice's no longer commits to these outputs.
    assert_not_finalized(coordinator.backend, exported)


def test_021_sign_bob(signer, state):
    bob = signer(BOB)
    krux = bob.as_signer(state["combined"])
    assert krux.policy["type"] == P2SH_P2WSH
    krux.sign()
    exported, fmt = krux.psbt_qr()
    assert fmt == FORMAT_NONE
    signed_psbt = PSBT.from_string(exported)
    assert signed_psbt.tx.serialize() == state["unsigned"].tx.serialize()
    assert (
        signed_psbt.inputs[0].redeem_script == state["unsigned"].inputs[0].redeem_script
    )
    assert (
        signed_psbt.inputs[0].witness_script
        == state["unsigned"].inputs[0].witness_script
    )
    assert {pub.sec() for pub in signed_psbt.inputs[0].partial_sigs} == {
        signer(ALICE).get_pubkey(0, 0),
        bob.get_pubkey(0, 0),
    }
    alice_signature = PSBT.from_string(state["combined"]).inputs[0].partial_sigs
    assert all(
        signed_psbt.inputs[0].partial_sigs[pub] == sig
        for pub, sig in alice_signature.items()
    )
    state["bob_partial"] = exported


def test_022_finalize(coordinator, state):
    state["hextx"] = assert_finalized(coordinator.backend, state["bob_partial"])


def test_022_finalized_nested_witness(coordinator, state):
    decoded = coordinator.backend.client.call("decoderawtransaction", state["hextx"])
    (vin,) = decoded["vin"]
    (entry,) = state["unsigned"].inputs
    assert vin["txid"] == state["funding_txid"]
    assert vin["vout"] == state["utxo"]["vout"]
    # scriptSig pushes only the witness program; CHECKMULTISIG runs in the witness.
    assert vin["scriptSig"]["hex"] == (b"\x22" + entry.redeem_script.data).hex()
    assert len(vin["txinwitness"]) == 4
    assert vin["txinwitness"][0] == ""
    assert vin["txinwitness"][-1] == entry.witness_script.data.hex()


def test_023_broadcast(core, coordinator, state):
    accepted = assert_mempool_accepts(coordinator.backend, state["hextx"])
    txid = assert_send_rawtx_accepts(coordinator.backend, state["hextx"])
    assert txid == accepted["txid"]
    assert txid in coordinator.backend.client.get_raw_mempool()
    block = generate_to_address(coordinator.backend, state["mining"], 1)[0]
    sync_blocks(coordinator.backend, core)
    assert txid in core.client.call("getblock", block)["tx"]
    assert_block_count(core, COINBASE_MATURITY + 3)
    assert_block_count(coordinator.backend, COINBASE_MATURITY + 3)
    assert core.client.get_raw_mempool() == []
    assert coordinator.backend.client.get_raw_mempool() == []
    state["broadcast"] = txid


def test_024_balance_after_broadcast(core, coordinator, state, to_sats):
    wallet = coordinator.get_wallet(ALICE_BOB)
    assert wallet.get_transaction(state["broadcast"])["confirmations"] == 1
    assert to_sats(wallet.get_balance()) == state["change_sats"]
    assert (
        to_sats(wallet.get_received_by_address(state["change"])) == state["change_sats"]
    )
    assert (
        to_sats(core.client.get_received_by_address(state["recipient"]))
        == TDATA.PAYMENT_SATS
    )
    assert coordinator.get_wallet(BOB_CHARLIE).get_balance() == 0
