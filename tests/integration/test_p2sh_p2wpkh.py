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
test_p2sh_p2wpkh.py

    summary:
        Fund a BIP49 watch-only wallet and check if Krux's recipient/change/fee
        review is same against Core's transaction data, then sign and export the
        PSBT through Krux.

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
        - missing utxo data: krux refuses to load without the previous tx,
          even with the amount declared, until the redeem script is there;
          then it cannot sign until the wallet adds the key origin
        - no change output: krux reports a 50% fee and signs; core only refuses
          the fee rate
        - fabricated previous tx, another key's redeem script and outputs
          above inputs: krux refuses to load
        - input amount off by one satoshi: refused with the previous tx
          attached; signed without it, and core rejects the signature
        - non-standard sighashes: krux loads the psbt and refuses to sign
        - krux signs the valid psbt (also its v2 flags and a v0 one on core
          >= 32); core finalizes, rejects a one-satoshi tamper and broadcasts
        - the ``core`` node sees the krux tx in a block

Build the daemon and run it with the bornal's ``pytest`` plugin:

    pytest --build-bitcoin latest --wallet tests/integration/test_p2sh_p2wpkh.py
"""

# pylint: disable=duplicate-code

from functools import partial

from pytest import fixture, mark, raises

from bornal.client import ClientError
from bornal.plugins.bitcoind import UNSPENDABLE_ADDRESS
from bornal.testing import (
    BASE_COINBASE_SUBSIDY,
    COINBASE_MATURITY,
    assert_block_count,
    assert_chain,
    assert_connection_count,
    assert_balance_eq,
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

from embit.ec import PublicKey
from embit.hashes import hash160
from embit.networks import NETWORKS
from embit.psbt import PSBT
from embit.script import p2wpkh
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
VSIZE = 166
MISMATCHED = [
    (NETWORKS["regtest"], P2PKH),
    (NETWORKS["regtest"], P2WPKH),
    (NETWORKS["regtest"], P2TR),
    (NETWORKS["main"], P2SH_P2WPKH),
]
SIGHASHES = [("NONE", 0x02), ("SINGLE", 0x03), ("ALL|ANYONECANPAY", 0x81)]
FEE_CASES = [
    # (fee, outputs, displayed percent)
    (0, 1_000_000, "0.1"),
    (100, 1_000_000, "0.1"),
    (1_000, 1_000_000, "0.1"),
    (1_005, 1_000_000, "0.1"),
    (166, 165_000, "0.1"),
    (1_099, 1_000_000, "0.1"),
    (1_100, 1_000_000, "0.2"),
    (2_005, 1_000_000, "0.2"),
    (2_100, 1_000_000, "0.3"),
]


@fixture(scope="module")
def test_factory():
    return partial(SinglesigTest, script_type=P2SH_P2WPKH)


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
    assert alice.backend.client.get_balance() == 0


def test_004_check_wallet_descriptors(coordinator, minikrux):
    alice = coordinator.get_wallet(ALICE)
    assert minikrux("alice").wallet.key.derivation == "m/49h/1h/0h"
    descriptors = alice.backend.client.call("listdescriptors")["descriptors"]
    assert len(descriptors) == 2
    assert {desc["internal"] for desc in descriptors} == {False, True}
    assert all(desc["desc"].startswith("sh(wpkh(") for desc in descriptors)


def test_005_check_bob(coordinator):
    bob = coordinator.get_wallet(BOB)
    assert_wallet_info(bob.backend, BOB, watchonly=True)
    info = bob.backend.client.get_wallet_info()
    assert info["descriptors"] is True
    assert info["private_keys_enabled"] is False
    assert bob.backend.client.get_balance() == 0


def test_006_mine(core, coordinator):
    address = get_new_address(core, "coinbase", "p2sh-segwit")
    generate_to_address(core, address, COINBASE_MATURITY + 1)
    sync_blocks(core, coordinator.backend)
    assert_block_count(core, COINBASE_MATURITY + 1)
    assert_block_count(coordinator.backend, COINBASE_MATURITY + 1)
    assert core.client.get_balance() >= BASE_COINBASE_SUBSIDY
    for name in coordinator.wallets:
        assert coordinator.get_wallet(name).backend.client.get_balance() == 0


def test_007_receive_address_first(coordinator, minikrux):
    for name in coordinator.wallets:
        core_addr = coordinator.get_wallet(name).backend.client.get_new_address(
            "", "p2sh-segwit"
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
    addr = alice.backend.client.get_new_address("", "p2sh-segwit")
    assert addr == next(minikrux("alice").wallet.obtain_addresses(i=1))

    txid = core.client.call("sendtoaddress", addr, to_btc(TDATA.FUNDING_SATS))
    assert txid in core.client.get_raw_mempool()
    assert alice.backend.client.get_balance() == 0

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
    assert coordinator.get_wallet(BOB).backend.client.get_balance() == 0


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


def test_012_create_unsigned_psbt(core, coordinator, state, to_btc, to_sats):
    alice = coordinator.get_wallet(ALICE)
    recipient = get_new_address(core, "recipient", "p2sh-segwit")
    res = alice.backend.client.wallet_create_funded_psbt(
        [],
        [{recipient: to_btc(TDATA.PAYMENT_SATS)}],
        0,
        {"change_type": "p2sh-segwit", "fee_rate": 1},
    )
    assert 0 < to_sats(res["fee"]) < 10_000
    assert res["changepos"] != -1

    state["psbt"] = res["psbt"]
    state["changepos"] = res["changepos"]
    state["fee"] = to_sats(res["fee"])
    state["recipient"] = recipient


def test_012_psbt_version(coordinator, state, core_version):
    decoded = coordinator.backend.client.decode_psbt(state["psbt"])
    assert decoded["psbt_version"] == (0 if core_version < 320000 else 2)


@mark.core_version(since="32.0")
def test_012_psbt_v0_on_core_32(coordinator, minikrux, state, to_btc):
    alice = coordinator.get_wallet(ALICE)
    psbt = alice.funded_psbt_v0(
        [],
        [{state["recipient"]: to_btc(TDATA.PAYMENT_SATS)}],
        {"change_type": "p2sh-segwit", "fee_rate": 1},
    )
    exported = minikrux("alice").sign_psbt(psbt)
    signed = alice.decode_psbt(exported)
    assert (signed["psbt_version"], signed["tx"]) == (0, alice.decode_psbt(psbt)["tx"])
    assert list(signed["inputs"][0]["partial_signatures"]) == [
        minikrux("alice").get_pubkey(0, 1).hex()
    ]

    hextx = assert_finalized(alice.backend, exported)
    assert_mempool_accepts(alice.backend, hextx)


def test_013_check_spends_utxo(coordinator, state, unsigned_tx, to_sats):
    decoded = coordinator.backend.client.decode_psbt(state["psbt"])

    (utxo,) = coordinator.get_wallet(ALICE).backend.client.list_unspent()
    (vin,) = unsigned_tx(decoded)["vin"]
    assert (vin["txid"], vin["vout"]) == (utxo["txid"], utxo["vout"])

    (inp,) = decoded["inputs"]
    assert inp["non_witness_utxo"]["txid"] == state["txid"]
    assert to_sats(inp["witness_utxo"]["amount"]) == TDATA.FUNDING_SATS
    assert inp["witness_utxo"]["scriptPubKey"]["address"] == state["address"]
    assert inp["witness_utxo"]["scriptPubKey"]["type"] == "scripthash"


def test_014_psbt_change_address(coordinator, minikrux, state, unsigned_tx):
    alice = minikrux("alice")
    tx = unsigned_tx(coordinator.backend.client.decode_psbt(state["psbt"]))

    changepos = state["changepos"]
    core_change = tx["vout"][changepos]["scriptPubKey"]["address"]
    krux_change = next(alice.wallet.obtain_addresses(branch_index=1))
    assert core_change == krux_change

    info = coordinator.get_wallet(ALICE).backend.client.get_address_info(core_change)
    hdkeypath = info["hdkeypath"].replace("'", "h")
    assert info["ismine"] is True
    assert info["ischange"] is True
    assert hdkeypath == alice.wallet.key.derivation + "/1/0"

    state["change"] = core_change


def test_015_psbt_outputs(coordinator, state, unsigned_tx, to_sats):
    decoded = coordinator.backend.client.decode_psbt(state["psbt"])
    tx = unsigned_tx(decoded)

    outs = {o["scriptPubKey"]["address"]: to_sats(o["value"]) for o in tx["vout"]}
    assert set(outs) == {state["recipient"], state["change"]}
    assert outs[state["recipient"]] == TDATA.PAYMENT_SATS
    assert sum(outs.values()) + state["fee"] == TDATA.FUNDING_SATS
    assert to_sats(decoded["fee"]) == state["fee"]

    state["change_sats"] = outs[state["change"]]


def test_016_psbt_input_derivation(coordinator, minikrux, state):
    alice = minikrux("alice")
    key = alice.wallet.key
    decoded = coordinator.backend.client.decode_psbt(state["psbt"])

    (inp,) = decoded["inputs"]
    (deriv,) = inp["bip32_derivs"]
    pubkey = alice.get_pubkey(0, 1)
    assert deriv["pubkey"] == pubkey.hex()
    assert deriv["master_fingerprint"] == key.fingerprint_hex_str()
    assert deriv["path"].replace("'", "h") == key.derivation + "/0/1"

    program = "0014" + hash160(pubkey).hex()
    assert inp["redeem_script"]["type"] == "witness_v0_keyhash"
    assert inp["redeem_script"]["hex"] == program


def test_017_psbt_unsigned(coordinator, minikrux, state, rawtx_from_psbt):
    alice = minikrux("alice")
    psbt = state["psbt"]

    (inp,) = coordinator.backend.client.decode_psbt(psbt)["inputs"]
    assert "partial_signatures" not in inp
    assert "final_scriptSig" not in inp
    assert "final_scriptwitness" not in inp

    missing_key = hash160(alice.get_pubkey(0, 1)).hex()
    analysis = coordinator.backend.client.analyze_psbt(psbt)
    assert analysis["next"] == "signer"
    for inp_analysis in analysis["inputs"]:
        assert inp_analysis["has_utxo"]
        assert not inp_analysis["is_final"]
        assert inp_analysis["next"] == "signer"
        assert inp_analysis["missing"] == {"signatures": [missing_key]}

    assert_not_finalized(coordinator.backend, psbt)
    assert_next_role(coordinator.backend, psbt, "signer")
    assert_mempool_rejects(
        coordinator.backend,
        rawtx_from_psbt(psbt),
        rejectreason=TDATA.NO_SCRIPTSIG_ERROR_REGEX,
    )


def test_018_psbt_wrong_signer(coordinator, minikrux, state, rawtx_from_psbt):
    bob = minikrux("bob")
    with raises(ValueError, match="cannot sign"):
        bob.sign_psbt(state["psbt"])
    assert "Path mismatch" not in "".join(bob.screens())

    unsigned = state["psbt"]
    assert_not_finalized(coordinator.backend, unsigned)
    assert_next_role(coordinator.backend, unsigned, "signer")
    assert_mempool_rejects(
        coordinator.backend,
        rawtx_from_psbt(unsigned),
        rejectreason=TDATA.NO_SCRIPTSIG_ERROR_REGEX,
    )


def test_019_psbt_invalid(coordinator, minikrux, state):
    rawtx = coordinator.backend.client.create_raw_transaction(
        [], [{state["recipient"]: 1}]
    )

    with raises(ValueError, match="invalid PSBT"):
        minikrux("alice").sign_psbt(rawtx)

    with raises(ClientError, match="TX decode failed"):
        coordinator.backend.client.finalize_psbt(rawtx)


def test_019_psbt_wrong_policy(minikrux, state):
    alice = minikrux("alice")
    psbt = state["psbt"]
    cases = [
        (TYPE_MULTISIG, P2SH, "Not a multisig PSBT"),
        (TYPE_MULTISIG, P2SH_P2WSH, "Not a multisig PSBT"),
        (TYPE_MULTISIG, P2WSH, "Not a multisig PSBT"),
        (TYPE_MINISCRIPT, P2WSH, "Not a miniscript PSBT"),
        (TYPE_MINISCRIPT, P2TR, "Not a miniscript PSBT"),
    ]

    for policy, purpose, err in cases:
        variant = alice.customize_wallet(policy, NETWORKS["regtest"], purpose)
        with raises(ValueError, match=f"Invalid PSBT: {err}"):
            variant.sign_psbt(psbt)


def test_019_psbt_mismatch_sign(coordinator, minikrux, state):
    # A path mismatch is a UX warning only. Krux signs and the same seed produces
    # a valid signature that Core accepts.
    alice = minikrux("alice")

    for net, purpose in MISMATCHED:
        variant = alice.customize_wallet(TYPE_SINGLESIG, net, purpose)

        # The user taps "Proceed?" on the warning at a krux device
        signed = variant.sign_psbt(state["psbt"])
        assert variant.screens()[0].endswith("PSBT: m/49h/1h/0h")

        hextx = assert_finalized(coordinator.backend, signed)
        assert_mempool_accepts(coordinator.backend, hextx)


def test_020_psbt_review(
    coordinator, minikrux, state, compact_text, to_full_summary, to_formatted_btc
):
    alice = minikrux("alice")
    alice.sign_psbt(state["psbt"])
    summary, spend, change = map(compact_text, alice.screens())

    assert summary == to_full_summary(
        TDATA.FUNDING_SATS, TDATA.PAYMENT_SATS, state["change_sats"], "0.1", VSIZE
    )
    payment = to_formatted_btc(TDATA.PAYMENT_SATS)
    assert spend == f"1.Spend:{state['recipient']}{payment}"

    change_path = coordinator.get_wallet(ALICE).account_path(state["change"])
    assert change == (
        f"1.Change:{change_path}{state['change']}"
        f"{to_formatted_btc(state['change_sats'])}"
    )


def test_021_psbt_rejects_without_utxo(
    coordinator, minikrux, state, rawtx_from_psbt, to_btc
):
    # krux cannot tell the input is nested segwit and asks for the previous transaction
    alice_wallet = coordinator.get_wallet(ALICE)
    (utxo,) = alice_wallet.backend.client.list_unspent()
    barepsbt = alice_wallet.backend.client.create_psbt(
        [{"txid": utxo["txid"], "vout": utxo["vout"]}],
        [{state["recipient"]: to_btc(TDATA.PAYMENT_SATS)}],
    )
    with raises(ValueError, match="Invalid PSBT: missing non_witness_utxo"):
        minikrux("alice").sign_psbt(barepsbt)

    (analysis,) = coordinator.backend.client.analyze_psbt(barepsbt)["inputs"]
    assert not analysis["has_utxo"]
    assert_not_finalized(coordinator.backend, barepsbt)
    assert_next_role(coordinator.backend, barepsbt, "updater")
    assert_mempool_rejects(
        coordinator.backend,
        rawtx_from_psbt(barepsbt),
        rejectreason=TDATA.NO_SCRIPTSIG_ERROR_REGEX,
    )

    state["barepsbt"] = barepsbt


def test_022_psbt_cannot_sign_without_derivation(
    coordinator, minikrux, state, rawtx_from_psbt
):
    # unlike a native segwit input, the node's UTXO set is not enough and the
    # spent output does not say it wraps a witness program, so core adds nothing
    alice = minikrux("alice")
    barepsbt = state["barepsbt"]
    assert coordinator.backend.client.call("utxoupdatepsbt", barepsbt) == barepsbt

    # neither does krux take the amount alone as proof of a segwit input
    (funded,) = PSBT.from_string(state["psbt"]).inputs
    declared = PSBT.from_string(barepsbt)
    declared.inputs[0].witness_utxo = funded.witness_utxo
    with raises(ValueError, match="Invalid PSBT: missing non_witness_utxo"):
        alice.sign_psbt(declared)

    # the redeem script makes it nested segwit, but without the key origin
    # krux finds no key of its own
    declared.inputs[0].redeem_script = funded.redeem_script
    updated = declared.to_string()
    (inp,) = coordinator.backend.client.decode_psbt(updated)["inputs"]
    assert "witness_utxo" in inp
    assert "redeem_script" in inp
    assert "non_witness_utxo" not in inp
    assert "bip32_derivs" not in inp

    with raises(ValueError, match="cannot sign"):
        alice.sign_psbt(updated)
    assert "Path mismatch" not in "".join(alice.screens())

    assert_not_finalized(coordinator.backend, updated)
    assert_next_role(coordinator.backend, updated, "updater")
    assert_mempool_rejects(
        coordinator.backend,
        rawtx_from_psbt(updated),
        rejectreason=TDATA.NO_SCRIPTSIG_ERROR_REGEX,
    )

    state["updatedpsbt"] = updated


def test_023_psbt_repaired_by_wallet(coordinator, minikrux, state):
    # only the watch-only wallet can add the derivation krux signs with
    alice = minikrux("alice")
    alice_wallet = coordinator.get_wallet(ALICE)
    repaired = alice_wallet.backend.client.wallet_process_psbt(
        state["updatedpsbt"], False
    )
    assert not repaired["complete"]

    (inp,) = coordinator.backend.client.decode_psbt(repaired["psbt"])["inputs"]
    (deriv,) = inp["bip32_derivs"]
    assert deriv["pubkey"] == alice.get_pubkey(0, 1).hex()
    alice.sign_psbt(repaired["psbt"])
    assert "Path mismatch" not in "".join(alice.screens())
    assert_not_finalized(coordinator.backend, repaired["psbt"])
    assert_next_role(coordinator.backend, repaired["psbt"], "signer")

    # ``createpsbt`` adds no change output: everything above the payment is fee
    state["nochangepsbt"] = repaired["psbt"]


def test_024_psbt_no_change_review(minikrux, state, compact_text, to_formatted_btc):
    fee = TDATA.FUNDING_SATS - TDATA.PAYMENT_SATS
    alice = minikrux("alice")
    alice.sign_psbt(state["nochangepsbt"])

    assert list(map(compact_text, alice.screens())) == [
        "Warning:Highfees!50.0%oftheamount.",
        f"Inputs(1):{to_formatted_btc(TDATA.FUNDING_SATS)}"
        f"Spend(1):{to_formatted_btc(TDATA.PAYMENT_SATS)}"
        f"Fee:{to_formatted_btc(fee)}(50.0%)~{fee / 134:.1f}sat/vB",
        f"1.Spend:{state['recipient']}{to_formatted_btc(TDATA.PAYMENT_SATS)}",
    ]


def test_025_psbt_no_change_sign(coordinator, minikrux, state, to_sats):
    alice = minikrux("alice")
    signed = alice.sign_psbt(state["nochangepsbt"])
    assert "Warning: High fees!\n50.0% of the amount." in alice.screens()

    hextx = assert_finalized(coordinator.backend, signed)
    assert_mempool_rejects(
        coordinator.backend, hextx, rejectreason=r"^max-fee-exceeded$"
    )

    # without ``maxfeerate`` the transaction is valid
    (accepted,) = coordinator.backend.client.call("testmempoolaccept", [hextx], 0)

    assert accepted["allowed"] is True

    # krux estimates 134 vB
    # (a shorter low-R signature can make it 133)
    assert accepted["vsize"] in (133, 134)
    assert to_sats(accepted["fees"]["base"]) == TDATA.FUNDING_SATS - TDATA.PAYMENT_SATS


def test_026_psbt_malicious_prev_tx(coordinator, minikrux, state):
    # a previous tx that pays half the real amount
    copied = PSBT.from_string(state["psbt"])
    (inp,) = copied.inputs
    fake_prev = Transaction.parse(inp.non_witness_utxo.serialize())
    fake_prev.vout[inp.vout].value //= 2
    inp.non_witness_utxo = fake_prev
    with raises(ValueError, match="Invalid PSBT: Previous txid doesn't match"):
        minikrux("alice").sign_psbt(copied)

    # Core refuses to parse too
    with raises(ClientError, match="Non-witness UTXO does not match outpoint hash"):
        coordinator.backend.client.decode_psbt(copied.to_string())


def test_026_psbt_malicious_redeem_script(coordinator, minikrux, state):
    # the program of another key (e.g., bob's) is refused before any review
    copied = PSBT.from_string(state["psbt"])
    (inp,) = copied.inputs
    script_hash = hash160(inp.redeem_script.data).hex()
    inp.redeem_script = p2wpkh(PublicKey.parse(minikrux("bob").get_pubkey(0, 1)))
    with raises(ValueError, match="Invalid PSBT: Redeem script doesn't match"):
        minikrux("alice").sign_psbt(copied)

    modified = copied.to_string()
    (analysis,) = coordinator.backend.client.analyze_psbt(modified)["inputs"]
    assert analysis["missing"] == {"redeemscript": script_hash}
    assert_not_finalized(coordinator.backend, modified)
    assert_next_role(coordinator.backend, modified, "updater")


@mark.parametrize("delta", [-1, 1])
def test_027_psbt_malicious_input_amount(minikrux, state, delta):
    # the coordinator could lie about the amount being spent, e.g., by one
    # satoshi with the previous tx attached krux catches it
    copied = PSBT.from_string(state["psbt"])
    copied.inputs[0].witness_utxo.value += delta
    err = "Invalid PSBT: Witness utxo doesn't match non_witness_utxo"
    with raises(ValueError, match=err):
        minikrux("alice").sign_psbt(copied)


@mark.parametrize("delta", [-1, 1])
def test_028_psbt_unverified_input_amount(
    coordinator, minikrux, state, compact_text, to_full_summary, delta
):
    # same lie without the previous tx: the redeem script makes it a segwit
    # input, so krux has nothing to compare against and signs the declared amount
    copied = PSBT.from_string(state["psbt"])
    (inp,) = copied.inputs
    inp.witness_utxo.value += delta
    inp.non_witness_utxo = None

    alice = minikrux("alice")
    signed = alice.sign_psbt(copied)
    funding = TDATA.FUNDING_SATS + delta
    assert compact_text(alice.screens()[0]) == to_full_summary(
        funding, TDATA.PAYMENT_SATS, state["change_sats"], "0.1", VSIZE
    )

    # the signature commits to the declared amount (BIP143): core finalizes
    # it, but the real UTXO makes it invalid
    hextx = assert_finalized(coordinator.backend, signed)
    assert_mempool_rejects(
        coordinator.backend, hextx, rejectreason=TDATA.BAD_SIGNATURE_ERROR_REGEX
    )


def test_029_psbt_outputs_exceeds_inputs(
    coordinator, minikrux, state, rawtx_from_psbt, to_btc
):
    # Try to spend more than what is capable
    with raises(ClientError, match="Insufficient funds"):
        coordinator.get_wallet(ALICE).backend.client.wallet_create_funded_psbt(
            [],
            [{state["recipient"]: to_btc(TDATA.FUNDING_SATS + TDATA.PAYMENT_SATS)}],
            0,
            {"change_type": "p2sh-segwit", "fee_rate": 1},
        )

    # modify the payment
    # krux should be able to refuse to even create signer
    copied = PSBT.from_string(state["psbt"])
    copied.outputs[1 - state["changepos"]].value = TDATA.FUNDING_SATS + 1
    with raises(ValueError, match="Invalid PSBT: outputs exceed inputs"):
        minikrux("alice").sign_psbt(copied)

    # Core also check the negative fee applied and consensus rejects the tx
    modified = copied.to_string()
    assert coordinator.backend.client.analyze_psbt(modified)["fee"] < 0
    assert_not_finalized(coordinator.backend, modified)
    assert_next_role(coordinator.backend, modified, "signer")
    assert_mempool_rejects(
        coordinator.backend,
        rawtx_from_psbt(modified),
        rejectreason=r"^bad-txns-in-belowout$",
    )


@mark.parametrize("sighash, flag", SIGHASHES)
def test_030_psbt_sighash(
    coordinator, minikrux, state, rawtx_from_psbt, core_version, sighash, flag
):
    # Core 29 does not add the requested sighash when sign=False.
    # Put it in the PSBT explicitly so all versions review the same input.
    alice_wallet = coordinator.get_wallet(ALICE)
    modified = PSBT.from_string(state["psbt"])
    modified.inputs[0].sighash_type = flag
    req = alice_wallet.backend.client.wallet_process_psbt(
        modified.to_string(), False, sighash
    )
    (inp,) = coordinator.backend.client.decode_psbt(req["psbt"])["inputs"]
    assert not req["complete"]
    assert inp["sighash"] == sighash

    # Krux will able to review the psbt, but will refuse to sign
    alice = minikrux("alice")
    alice.sign_psbt(state["psbt"])
    review = alice.screens()
    assert review[0].startswith("Inputs (1):")
    err = f"Input 0 has non-standard sighash type: 0x{flag:02x}"
    with raises(ValueError, match=err):
        alice.sign_psbt(req["psbt"])
    assert alice.screens() == review

    # Core 29 reports these unsigned inputs as signer-ready; 30+ reports updater.
    next_role = "signer" if core_version < 300000 else "updater"
    unsigned = req["psbt"]
    assert_not_finalized(coordinator.backend, unsigned)
    assert_next_role(coordinator.backend, unsigned, next_role)
    assert_mempool_rejects(
        coordinator.backend,
        rawtx_from_psbt(unsigned),
        rejectreason=TDATA.NO_SCRIPTSIG_ERROR_REGEX,
    )


def test_031_psbt_sign(coordinator, minikrux, state, to_sats):
    # Check if all well before sign
    alice_coord = coordinator.get_wallet(ALICE)
    psbt = state["psbt"]
    assert to_sats(alice_coord.backend.client.analyze_psbt(psbt)["fee"]) == state["fee"]
    assert_not_finalized(alice_coord.backend, psbt)
    assert_next_role(alice_coord.backend, psbt, "signer")

    # sign it
    alice = minikrux("alice")
    signed = alice.sign_psbt(psbt)
    assert "Path mismatch" not in "".join(alice.screens())

    # krux adds one signature from the key core asked for in test_017
    (inp,) = PSBT.from_string(signed).inputs
    assert [pub.sec() for pub in inp.partial_sigs] == [alice.get_pubkey(0, 1)]

    # check if was correctly signed (core shows "finalizer")
    assert_next_role(alice_coord.backend, signed, "finalizer")

    state["signedpsbt"] = signed


def test_032_psbt_signed_keeps_tx(coordinator, state, to_sats, unsigned_tx):
    before = coordinator.backend.client.decode_psbt(state["psbt"])
    after = coordinator.backend.client.decode_psbt(state["signedpsbt"])
    assert after["psbt_version"] == before["psbt_version"]
    assert unsigned_tx(after) == unsigned_tx(before)
    assert to_sats(after["fee"]) == state["fee"]


@mark.core_version(since="32.0")
def test_032_psbt_v2_signer(coordinator, minikrux, state):
    # a signer must clear the PSBTv2 modifiable flags (BIP 370)
    flags = ("inputs_modifiable", "outputs_modifiable", "has_sighash_single")
    psbt = PSBT.from_string(state["psbt"])
    psbt.set_tx_modifiable(0b011)
    decoded = coordinator.backend.client.decode_psbt(psbt.to_string())
    assert [decoded[flag] for flag in flags] == [True, True, False]

    signed = minikrux("alice").sign_psbt(psbt)
    decoded = coordinator.backend.client.decode_psbt(signed)
    assert [decoded[flag] for flag in flags] == [False, False, False]


def test_033_psbt_finalize(coordinator, state, to_sats):
    hextx = assert_finalized(coordinator.backend, state["signedpsbt"])
    accepted = assert_mempool_accepts(coordinator.backend, hextx)
    assert to_sats(accepted["fees"]["base"]) == state["fee"]

    state["signed"] = hextx


def test_034_tx_tampered_output(coordinator, state):
    # a one-satoshi output change breaks the signature, even with a higher fee
    tampered = Transaction.parse(bytes.fromhex(state["signed"]))
    tampered.vout[0].value -= 1
    assert_mempool_rejects(
        coordinator.backend,
        tampered.serialize().hex(),
        rejectreason=TDATA.BAD_SIGNATURE_ERROR_REGEX,
    )


def test_035_broadcast(core, coordinator, state):
    # Once signed say to coordinator to broadcast it
    alice = coordinator.get_wallet(ALICE)
    txid = assert_send_rawtx_accepts(alice.backend, state["signed"])
    assert alice.backend.client.get_raw_mempool() == [txid]
    assert alice.backend.client.get_transaction(txid)["confirmations"] == 0

    # Mine a little to be confirmed by regtest network
    (blockhash,) = generate_to_address(alice.backend, UNSPENDABLE_ADDRESS, 1)
    sync_blocks(alice.backend, core)
    assert_block_count(core, COINBASE_MATURITY + 3)
    assert_block_count(alice.backend, COINBASE_MATURITY + 3)
    assert txid in core.client.call("getblock", blockhash)["tx"]
    assert coordinator.backend.client.get_raw_mempool() == []

    state["broadcast"] = txid


def test_036_balance_after_broadcast(core, coordinator, state, to_sats):
    alice = coordinator.get_wallet(ALICE).backend.client
    change, change_sats = state["change"], state["change_sats"]

    assert alice.get_transaction(state["broadcast"])["confirmations"] == 1
    assert to_sats(alice.get_balance()) == change_sats
    assert to_sats(alice.get_received_by_address(change)) == change_sats
    received = core.client.get_received_by_address(state["recipient"])
    assert to_sats(received) == TDATA.PAYMENT_SATS


def test_037_send_fee_cases(core, coordinator, state, to_btc):
    # one fresh UTXO per fee case: its outputs plus the fee
    alice = coordinator.get_wallet(ALICE)
    state["fee_txids"] = []
    for fee, outputs, _ in FEE_CASES:
        addr = alice.backend.client.get_new_address("", "p2sh-segwit")
        txid = core.client.call("sendtoaddress", addr, to_btc(outputs + fee))
        state["fee_txids"].append(txid)

    generate_to_address(core, UNSPENDABLE_ADDRESS, 1)
    sync_blocks(core, coordinator.backend)
    assert_block_count(core, COINBASE_MATURITY + 4)
    assert_block_count(coordinator.backend, COINBASE_MATURITY + 4)
    assert core.client.get_raw_mempool() == []


def test_038_create_fee_psbts(core, coordinator, state, to_btc, to_sats):
    # ``createpsbt`` fixes both outputs, so each fee is the one its case names
    alice = coordinator.get_wallet(ALICE)
    unspent = {u["txid"]: u for u in alice.backend.client.list_unspent()}
    state["fee_cases"] = []

    for txid, (fee, outputs, percent) in zip(state["fee_txids"], FEE_CASES):
        utxo = unspent[txid]
        assert to_sats(utxo["amount"]) == outputs + fee

        recipient = get_new_address(core, "fee-rounding", "p2sh-segwit")
        change = alice.backend.client.call("getrawchangeaddress", "p2sh-segwit")
        psbt = alice.backend.client.create_psbt(
            [{"txid": txid, "vout": utxo["vout"]}],
            [{recipient: to_btc(outputs - 10_000)}, {change: to_btc(10_000)}],
        )
        psbt = alice.backend.client.wallet_process_psbt(psbt, False)["psbt"]

        # core computes the same fee the case was built for
        assert to_sats(alice.backend.client.decode_psbt(psbt)["fee"]) == fee
        state["fee_cases"].append(
            {
                "psbt": psbt,
                "sats": (outputs + fee, outputs - 10_000, 10_000),
                "percent": percent,
                "recipient": recipient,
                "change": change,
                "change_path": alice.account_path(change),
            }
        )


@mark.parametrize("index", range(len(FEE_CASES)))
def test_039_psbt_review_fee_rounding(
    minikrux, state, compact_text, to_full_summary, to_formatted_btc, index
):
    case = state["fee_cases"][index]
    _, payment, change = case["sats"]
    alice = minikrux("alice")
    alice.sign_psbt(case["psbt"])
    assert list(map(compact_text, alice.screens())) == [
        to_full_summary(*case["sats"], case["percent"], VSIZE),
        f"1.Spend:{case['recipient']}{to_formatted_btc(payment)}",
        f"1.Change:{case['change_path']}{case['change']}{to_formatted_btc(change)}",
    ]
