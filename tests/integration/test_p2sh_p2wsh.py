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
        Fund an Alice/Bob 2-of-2 wallet, check each `Minikrux` review, sequentially
        sign through Core, then broadcast and confirm the exported transaction.
    targets:
        Two Core regtest nodes and three `Minikrux` signers using public BIP39 vectors.
        The coordinator has distinct Alice/Bob and Bob/Charlie watch-only wallets.
        `Minikrux` cannot load a multisig descriptor with a regtest key yet.
        This is a current Krux firmware limitation: users can configure only
        `mainnet` or `testnet`. Testnet and regtest share address and extended
        key versions for P2SH, so we use testnet keys with Core on regtest.
        As a workaround, compare derived scriptPubKeys across the two networks.
    strategy:
        Check the network initialization, descriptors, receive/change paths and
        funding first.
        Reject unsigned and wrong-wallet PSBTs. Krux reviews but refuses to
        sign non-standard sighashes, and signs an explicit SIGHASH_ALL.
        After Alice signs, substitute the recipient: Bob must show it and
        Core must reject the stale signature.
        Change sent to Bob/Charlie must appear as a spend to Bob, even with the
        Alice/Bob output metadata left attached.
        After both sign, replace the recipient again: Core must reject the
        modified PSBT and transaction. The original confirms on both nodes,
        with recipient and change balances checked independently.
        Krux is driven through its ``Home > Sign > PSBT`` page (``Minikrux``);
        it proceeds on every prompt and reviews are read from ``screens()``.

Run the whole module: numbered tests share a bornal lab and transaction state::

    pytest --build-bitcoin latest --wallet tests/integration/test_p2sh_p2wsh.py
"""

# Follow test_p2sh.py step by step so the two multisig labs read alike.
# pylint: disable=duplicate-code

from functools import partial

from pytest import fixture, mark, raises

from bornal.client import ClientError
from bornal.testing import (
    COINBASE_MATURITY,
    BASE_COINBASE_SUBSIDY,
    assert_balance_eq,
    assert_balance_ge,
    assert_chain,
    assert_connection_count,
    assert_block_count,
    assert_wallet_info,
    assert_next_role,
    assert_send_rawtx_accepts,
    assert_finalized,
    assert_mempool_accepts,
    assert_mempool_rejects,
    assert_not_finalized,
    connect_p2p,
    generate_to_address,
    get_new_address,
    sync_blocks,
)
from embit.networks import NETWORKS
from embit.psbt import PSBT
from embit.transaction import Transaction
from embit.hashes import hash160
from embit import bip32
from embit.finalizer import parse_multisig
from embit.script import address_to_scriptpubkey, p2sh, p2wsh

from krux.key import P2SH_P2WSH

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
ESTIMATED_VSIZE = 208
DISPLAY_FEE_PERCENT = "0.1"
SIGHASHES = [("NONE", 0x02), ("SINGLE", 0x03), ("ALL|ANYONECANPAY", 0x81)]


@fixture(scope="module")
def test_factory():
    return partial(MultisigTest, script_type=P2SH_P2WSH)


@fixture(name="expected_review")
def _fixture_expected_review(state, to_formatted_btc):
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
    assert_balance_eq(core, 0)


def test_003_watchonly_wallets(coordinator):
    assert coordinator.wallets == [ALICE_BOB, BOB_CHARLIE]
    assert sorted(coordinator.backend.client.list_wallets()) == [ALICE_BOB, BOB_CHARLIE]


def test_004_alice_bob_wallet(coordinator):
    wallet = coordinator.get_wallet(ALICE_BOB)
    assert_wallet_info(wallet.backend, ALICE_BOB, watchonly=True)
    assert wallet.get_wallet_info()["descriptors"] is True
    assert_balance_eq(wallet.backend, 0)
    descriptors = wallet.call("listdescriptors")["descriptors"]
    assert len(descriptors) == 2
    assert {d["internal"] for d in descriptors} == {False, True}
    assert all(d["desc"].startswith("sh(wsh(sortedmulti(2,") for d in descriptors)


def test_005_bob_charlie_wallet(coordinator, minikrux):
    assert minikrux(CHARLIE).wallet.key.derivation == "m/48h/1h/0h/1h"
    wallet = coordinator.get_wallet(BOB_CHARLIE)
    assert_wallet_info(wallet.backend, BOB_CHARLIE, watchonly=True)
    assert wallet.get_wallet_info()["descriptors"] is True
    assert_balance_eq(wallet.backend, 0)
    descriptors = wallet.call("listdescriptors")["descriptors"]
    assert len(descriptors) == 2
    assert {d["internal"] for d in descriptors} == {False, True}
    assert all(d["desc"].startswith("sh(wsh(sortedmulti(2,") for d in descriptors)
    receive = wallet.get_new_address("other-wallet", "p2sh-segwit")
    assert address_to_scriptpubkey(receive) == address_to_scriptpubkey(
        next(minikrux(CHARLIE).wallet.obtain_addresses())
    )
    assert address_to_scriptpubkey(receive) != address_to_scriptpubkey(
        next(minikrux(ALICE).wallet.obtain_addresses())
    )


def test_006_mine(core, coordinator, state):
    mining = get_new_address(core, "mining")
    generate_to_address(core, mining, COINBASE_MATURITY + 1)
    sync_blocks(core, coordinator.backend)
    assert_block_count(core, COINBASE_MATURITY + 1)
    assert_block_count(coordinator.backend, COINBASE_MATURITY + 1)
    assert_balance_ge(core, BASE_COINBASE_SUBSIDY)
    assert_balance_eq(coordinator.get_wallet(ALICE_BOB).backend, 0)
    assert_balance_eq(coordinator.get_wallet(BOB_CHARLIE).backend, 0)
    state["mining"] = mining


def test_007_check_alice_receive_address(coordinator, minikrux, state):
    wallet = minikrux(ALICE).wallet
    assert wallet.key.derivation == "m/48h/1h/0h/1h"
    receive = coordinator.get_wallet(ALICE_BOB).get_new_address(
        "funding", "p2sh-segwit"
    )
    assert address_to_scriptpubkey(receive) == address_to_scriptpubkey(
        next(wallet.obtain_addresses())
    )
    state["receive"] = receive


def test_007_check_bob_receive_address(minikrux, state):
    wallet = minikrux(BOB).wallet
    assert wallet.key.derivation == "m/48h/1h/0h/1h"
    assert address_to_scriptpubkey(state["receive"]) == address_to_scriptpubkey(
        next(wallet.obtain_addresses())
    )


def test_008_alice_bob_change_addresses_for_alice(coordinator, minikrux):
    wallet = coordinator.get_wallet(ALICE_BOB)
    descriptors = wallet.call("listdescriptors")["descriptors"]
    (internal,) = [d for d in descriptors if d["internal"]]
    assert internal["active"] is True
    assert internal["next"] == 0
    expected = wallet.call("deriveaddresses", internal["desc"], [0, 9])
    assert [address_to_scriptpubkey(address) for address in expected] == [
        address_to_scriptpubkey(
            next(minikrux(ALICE).wallet.obtain_addresses(i=i, branch_index=1))
        )
        for i in range(10)
    ]


def test_008_alice_bob_change_addresses_for_bob(coordinator, minikrux):
    wallet = coordinator.get_wallet(ALICE_BOB)
    (internal,) = [
        d for d in wallet.call("listdescriptors")["descriptors"] if d["internal"]
    ]
    expected = wallet.call("deriveaddresses", internal["desc"], [0, 9])
    assert [address_to_scriptpubkey(address) for address in expected] == [
        address_to_scriptpubkey(
            next(minikrux(BOB).wallet.obtain_addresses(i=i, branch_index=1))
        )
        for i in range(10)
    ]


def test_008_bob_charlie_change_addresses_for_charlie(coordinator, minikrux):
    wallet = coordinator.get_wallet(BOB_CHARLIE)
    (internal,) = [
        d for d in wallet.call("listdescriptors")["descriptors"] if d["internal"]
    ]
    assert internal["active"] is True
    assert internal["next"] == 0
    expected = wallet.call("deriveaddresses", internal["desc"], [0, 9])
    assert [address_to_scriptpubkey(address) for address in expected] == [
        address_to_scriptpubkey(
            next(minikrux(CHARLIE).wallet.obtain_addresses(i=i, branch_index=1))
        )
        for i in range(10)
    ]


def test_009_send_to_alice_bob(core, coordinator, state, to_btc):
    txid = core.client.call(
        "sendtoaddress", state["receive"], to_btc(TDATA.FUNDING_SATS)
    )
    assert txid in core.client.get_raw_mempool()
    assert_balance_eq(coordinator.get_wallet(ALICE_BOB).backend, 0)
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
    assert_balance_eq(coordinator.get_wallet(BOB_CHARLIE).backend, 0)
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
    assert payment.script_pubkey == address_to_scriptpubkey(state["recipient"])
    assert payment.value == TDATA.PAYMENT_SATS
    fee_sats = TDATA.FUNDING_SATS - sum(out.value for out in outputs)
    assert fee_sats == to_sats(funded["fee"])
    state.update(
        change=change.script_pubkey.address(NETWORKS["regtest"]),
        change_sats=change.value,
        fee_sats=fee_sats,
    )


def test_013_input_derivations(minikrux, state):
    origins = state["unsigned"].inputs[0].bip32_derivations
    assert {pub.sec(): der.derivation for pub, der in origins.items()} == {
        minikrux(ALICE).get_pubkey(0, 0): bip32.parse_path("m/48h/1h/0h/1h/0/0"),
        minikrux(BOB).get_pubkey(0, 0): bip32.parse_path("m/48h/1h/0h/1h/0/0"),
    }
    assert {pub.sec(): der.fingerprint for pub, der in origins.items()} == {
        minikrux(ALICE).get_pubkey(0, 0): minikrux(ALICE).wallet.key.fingerprint,
        minikrux(BOB).get_pubkey(0, 0): minikrux(BOB).wallet.key.fingerprint,
    }


def test_013_nested_input_scripts(minikrux, state):
    (entry,) = state["unsigned"].inputs
    threshold, pubkeys = parse_multisig(entry.witness_script)
    assert threshold == 2
    assert [pub.sec() for pub in pubkeys] == sorted(
        [minikrux(ALICE).get_pubkey(0, 0), minikrux(BOB).get_pubkey(0, 0)]
    )
    assert entry.redeem_script == p2wsh(entry.witness_script)
    assert entry.witness_utxo.script_pubkey == p2sh(entry.redeem_script)
    assert entry.witness_utxo.value == TDATA.FUNDING_SATS
    assert entry.non_witness_utxo.txid().hex() == state["funding_txid"]
    assert entry.non_witness_utxo.vout[entry.vout] == entry.witness_utxo


def test_013_nested_change_scripts(minikrux, state):
    change = state["unsigned"].outputs[state["funded"]["changepos"]]
    threshold, pubkeys = parse_multisig(change.witness_script)
    assert threshold == 2
    assert [pub.sec() for pub in pubkeys] == sorted(
        [minikrux(ALICE).get_pubkey(1, 0), minikrux(BOB).get_pubkey(1, 0)]
    )
    assert change.redeem_script == p2wsh(change.witness_script)
    assert change.script_pubkey == p2sh(change.redeem_script)


def test_014_alice_review(minikrux, state, compact_text, expected_review):
    assert address_to_scriptpubkey(state["change"]) == address_to_scriptpubkey(
        next(minikrux(ALICE).wallet.obtain_addresses(branch_index=1))
    )
    alice = minikrux(ALICE)
    alice.sign_psbt(state["unsigned"])
    messages = alice.screens()
    assert list(map(compact_text, messages)) == expected_review


def test_015_psbt_unsigned(coordinator, minikrux, state):
    assert_not_finalized(coordinator.backend, state["unsigned"].to_string())
    analysis = assert_next_role(
        coordinator.backend, state["unsigned"].to_string(), "signer"
    )
    (entry,) = analysis["inputs"]
    assert entry["has_utxo"] is True
    assert entry["is_final"] is False
    assert set(entry["missing"]["signatures"]) == {
        hash160(minikrux(ALICE).get_pubkey(0, 0)).hex(),
        hash160(minikrux(BOB).get_pubkey(0, 0)).hex(),
    }


def test_016_wrong_wallet(minikrux, state):
    with raises(ValueError, match="policy mismatch"):
        minikrux(CHARLIE).sign_psbt(state["unsigned"])


def test_016_bob_signature_alone_cannot_finalize(coordinator, minikrux, state):
    exported = minikrux(BOB).sign_psbt(state["unsigned"])
    partial_psbt = PSBT.from_string(exported)
    assert partial_psbt.tx.serialize() == state["unsigned"].tx.serialize()
    assert {pub.sec() for pub in partial_psbt.inputs[0].partial_sigs} == {
        minikrux(BOB).get_pubkey(0, 0)
    }
    assert_not_finalized(coordinator.backend, exported)
    assert_next_role(coordinator.backend, exported, "signer")


@mark.parametrize("sighash, flag", SIGHASHES)
def test_016_psbt_sighash(coordinator, minikrux, state, sighash, flag):
    # Core 29 does not add the requested sighash when sign=False.
    # Put it in the PSBT explicitly so all versions review the same input.
    modified = PSBT.from_string(state["unsigned"].to_string())
    modified.inputs[0].sighash_type = flag
    req = coordinator.get_wallet(ALICE_BOB).backend.client.wallet_process_psbt(
        modified.to_string(), False, sighash
    )
    (inp,) = coordinator.backend.client.decode_psbt(req["psbt"])["inputs"]
    assert not req["complete"]
    assert inp["sighash"] == sighash
    assert not PSBT.from_string(req["psbt"]).inputs[0].partial_sigs

    # Krux reviews the transaction but refuses to sign with this sighash.
    alice = minikrux(ALICE)
    alice.sign_psbt(state["unsigned"])
    review = alice.screens()
    assert review[0].startswith("Inputs (1):")
    err = f"Input 0 has non-standard sighash type: 0x{flag:02x}"
    with raises(ValueError, match=err):
        alice.sign_psbt(req["psbt"])
    assert alice.screens() == review
    assert_not_finalized(coordinator.backend, req["psbt"])


def test_016_psbt_sighash_all(coordinator, minikrux, state):
    # Watch-only Core never signs here. Krux must accept an explicit SIGHASH_ALL
    # and the resulting signature must commit with that type (last byte 0x01).
    modified = PSBT.from_string(state["unsigned"].to_string())
    modified.inputs[0].sighash_type = 0x01
    req = coordinator.get_wallet(ALICE_BOB).backend.client.wallet_process_psbt(
        modified.to_string(), False, "ALL"
    )
    (inp,) = coordinator.backend.client.decode_psbt(req["psbt"])["inputs"]
    assert not req["complete"]
    assert inp["sighash"] == "ALL"
    assert not PSBT.from_string(req["psbt"]).inputs[0].partial_sigs
    alice = minikrux(ALICE)
    exported = PSBT.from_string(alice.sign_psbt(req["psbt"]))
    assert exported.tx.serialize() == state["unsigned"].tx.serialize()
    sigs = exported.inputs[0].partial_sigs
    assert {pub.sec() for pub in sigs} == {alice.get_pubkey(0, 0)}
    assert all(sig[-1] == 0x01 for sig in sigs.values())
    assert_not_finalized(coordinator.backend, exported.to_string())


def test_017_sign_alice(minikrux, state):
    alice = minikrux(ALICE)
    assert alice.wallet.policy["type"] == P2SH_P2WSH
    exported = alice.sign_psbt(state["unsigned"])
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


def test_018_combine_alice(coordinator, minikrux, state):
    combined = coordinator.backend.client.call(
        "combinepsbt", [state["unsigned"].to_string(), state["alice_partial"]]
    )
    signed_psbt = PSBT.from_string(combined)
    assert signed_psbt.tx.serialize() == state["unsigned"].tx.serialize()
    assert {pub.sec() for pub in signed_psbt.inputs[0].partial_sigs} == {
        minikrux(ALICE).get_pubkey(0, 0)
    }
    assert_not_finalized(coordinator.backend, combined)
    state["combined"] = combined


def test_019_bob_review(minikrux, state, compact_text, expected_review):
    assert address_to_scriptpubkey(state["change"]) == address_to_scriptpubkey(
        next(minikrux(BOB).wallet.obtain_addresses(branch_index=1))
    )
    bob = minikrux(BOB)
    bob.sign_psbt(state["combined"])
    messages = bob.screens()
    assert list(map(compact_text, messages)) == expected_review


def test_019_bob_reviews_bob_charlie_output_as_spend(
    coordinator, minikrux, state, compact_text, to_formatted_btc
):
    modified = PSBT.from_string(state["unsigned"].to_string())
    changepos = state["funded"]["changepos"]
    change = modified.outputs[changepos]
    replacement = coordinator.get_wallet(BOB_CHARLIE).call(
        "getrawchangeaddress", "p2sh-segwit"
    )
    change.script_pubkey = address_to_scriptpubkey(replacement)
    assert change.script_pubkey != p2sh(change.redeem_script)
    bob = minikrux(BOB)
    bob.sign_psbt(modified)
    summary, first_spend, second_spend = map(compact_text, bob.screens())
    total = TDATA.PAYMENT_SATS + state["change_sats"]
    assert summary == (
        f"Inputs(1):{to_formatted_btc(TDATA.FUNDING_SATS)}"
        f"Spend(2):{to_formatted_btc(total)}"
        f"Fee:{to_formatted_btc(state['fee_sats'])}({DISPLAY_FEE_PERCENT}%)"
        f"~{state['fee_sats'] / ESTIMATED_VSIZE:.1f}sat/vB"
    )
    spends = [
        f"Spend:{state['recipient']}{to_formatted_btc(TDATA.PAYMENT_SATS)}",
        f"Spend:{replacement}{to_formatted_btc(state['change_sats'])}",
    ]
    if changepos == 0:
        spends.reverse()
    assert first_spend == "1." + spends[0]
    assert second_spend == "2." + spends[1]


def test_020_tampered_recipient_after_alice(
    core, coordinator, minikrux, state, compact_text, to_formatted_btc
):
    # Simulate a coordinator replacing the recipient after Alice has signed.
    # Keep her signature and the payment amount, but change the payment script.
    # Bob has no knowledge of the original recipient, so his review must show
    # the replacement address. Even if he approves and signs, Alice's signature
    # commits to the original outputs and is invalid for the modified transaction.
    # Core must reject combining the two different transactions and must not
    # finalize the modified PSBT, even though both signatures are present.
    tampered = PSBT.from_string(state["combined"])
    replacement = get_new_address(core, "swapped-recipient", "legacy")
    payment_index = 1 - state["funded"]["changepos"]
    tampered.outputs[payment_index].script_pubkey = address_to_scriptpubkey(replacement)
    bob = minikrux(BOB)
    exported = bob.sign_psbt(tampered)
    messages = bob.screens()
    assert (
        compact_text(messages[1])
        == f"1.Spend:{replacement}{to_formatted_btc(TDATA.PAYMENT_SATS)}"
    )
    assert state["recipient"] not in "".join(map(compact_text, messages))
    assert {pub.sec() for pub in PSBT.from_string(exported).inputs[0].partial_sigs} == {
        minikrux(ALICE).get_pubkey(0, 0),
        minikrux(BOB).get_pubkey(0, 0),
    }
    with raises(ClientError, match="different transactions"):
        coordinator.backend.client.call("combinepsbt", [state["combined"], exported])
    assert_not_finalized(coordinator.backend, exported)


def test_021_sign_bob(minikrux, state):
    bob = minikrux(BOB)
    assert bob.wallet.policy["type"] == P2SH_P2WSH
    exported = bob.sign_psbt(state["combined"])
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
        minikrux(ALICE).get_pubkey(0, 0),
        bob.get_pubkey(0, 0),
    }
    alice_signature = PSBT.from_string(state["combined"]).inputs[0].partial_sigs
    assert all(
        signed_psbt.inputs[0].partial_sigs[pub] == sig
        for pub, sig in alice_signature.items()
    )
    state["bob_partial"] = exported


def test_021_tampered_recipient_after_bob(core, coordinator, state):
    # Simulate the coordinator replacing the recipient after both cosigners
    # approved and signed the original PSBT. Neither signature commits to the
    # modified outputs, although both signatures are still present.
    # Core must refuse to finalize that PSBT. Even if the coordinator bypasses
    # finalization and modifies the extracted transaction directly, script
    # verification must reject it. Keep the original PSBT for the next test.
    original = PSBT.from_string(state["bob_partial"])
    tampered = PSBT.from_string(state["bob_partial"])
    replacement = get_new_address(core, "swapped-after-bob", "legacy")
    payment_index = 1 - state["funded"]["changepos"]
    replacement_script = address_to_scriptpubkey(replacement)
    assert replacement_script != original.outputs[payment_index].script_pubkey
    tampered.outputs[payment_index].script_pubkey = replacement_script
    assert len(tampered.inputs[0].partial_sigs) == 2
    assert tampered.inputs[0].partial_sigs == original.inputs[0].partial_sigs
    assert_not_finalized(coordinator.backend, tampered.to_string())

    hextx = assert_finalized(coordinator.backend, state["bob_partial"])
    tx = Transaction.parse(bytes.fromhex(hextx))
    tx.vout[payment_index].script_pubkey = replacement_script
    assert_mempool_rejects(
        coordinator.backend,
        tx.serialize().hex(),
        rejectreason=TDATA.BAD_SIGNATURE_ERROR_REGEX,
    )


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
    assert_balance_eq(coordinator.get_wallet(BOB_CHARLIE).backend, 0)
