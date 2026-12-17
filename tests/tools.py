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
tools.py

Shared lab for the integration tests: the ``Coordinator`` (Core RPC client with
watch-only wallets), the ``Signer`` (airgap Krux wallet), the ``SinglesigTest``
bornal test and the ``TEST_DATA`` every module reads.

``tests/conftest.py`` imports this module *after* installing the MicroPython
stand-ins: ``krux.*`` cannot be imported before them.
"""

from collections import namedtuple
from dataclasses import dataclass
from unittest import mock

from bornal.daemon import free_port
from bornal.node import Backend, IntegrationTest
from bornal.plugins.bitcoind import BitcoindClient
from bornal.testing import create_wallet

from embit import bip32
from embit.descriptor import checksum
from embit.networks import NETWORKS
from embit.psbt import PSBT

from krux.input import BUTTON_ENTER, BUTTON_PAGE, BUTTON_PAGE_PREV
from krux.key import (
    Key,
    P2PKH,
    P2SH,
    P2SH_P2WPKH,
    P2SH_P2WSH,
    P2TR,
    P2WPKH,
    P2WSH,
    TYPE_MULTISIG,
    TYPE_SINGLESIG,
)
from krux.pages.home_pages.home import Home
from krux.pages.qr_capture import QRCodeCapture
from krux.qr import FORMAT_NONE
from krux.settings import ELLIPSIS
from krux.wallet import Wallet

# krux's own mocked-context factory for page tests
from pages import create_ctx

__all__ = (
    "TEST_DATA",
    "TREZOR_VECTORS",
    "Coordinator",
    "Minikrux",
    "SinglesigTest",
    "MultisigTest",
)

ALICE = "alice"
BOB = "bob"
CHARLIE = "charlie"
ALICE_BOB = "alice-bob"
BOB_CHARLIE = "bob-charlie"

SATOSHIS = 100_000_000
SEQUENCE_FINAL = 0xFFFFFFFF
FUNDING_SATS = 150_000_123
PAYMENT_SATS = 100_000_017
NO_WITNESS_ERROR_REGEX = (
    r"^(?:mandatory|mempool)-script-verify-flag-failed "
    r"\(Witness program hash mismatch\)$"
)
# a P2SH input with an empty scriptSig shows no redeem script: policy refuses
# it before any script runs
NO_SCRIPTSIG_ERROR_REGEX = r"^bad-txns-nonstandard-inputs$"
BAD_SIGNATURE_ERROR_REGEX = (
    r"^(?:mandatory-script-verify-flag-failed \(Script evaluated without error "
    r"but finished with a false/empty top stack element\)"
    r"|mempool-script-verify-flag-failed "
    r"\(Signature must be zero for failed CHECK\(MULTI\)SIG operation\))$"
)
APPROVE = (
    BUTTON_ENTER,  # Load from camera
    BUTTON_PAGE,  # Review Again -> Sign to QR code
    BUTTON_ENTER,  # Sign to QR code
)
EXPORT_XPUB = (
    BUTTON_PAGE,  # XPUB - Text -> XPUB - QR Code
    BUTTON_ENTER,  # XPUB - QR Code
    BUTTON_PAGE_PREV,  # XPUB - Text -> Back
    BUTTON_ENTER,  # Back
)
DESCRIPTORS = {
    P2PKH: "pkh(%s/<0;1>/*)",
    P2SH_P2WPKH: "sh(wpkh(%s/<0;1>/*))",
    P2WPKH: "wpkh(%s/<0;1>/*)",
    P2TR: "tr(%s/<0;1>/*)",
}

EMPTY_WITNESS_ERROR_REGEX = (
    r"^(?:mandatory|mempool)-script-verify-flag-failed "
    r"\(Witness program was passed an empty witness\)$"
)
BAD_SCHNORR_ERROR_REGEX = (
    r"^(?:mandatory|mempool)-script-verify-flag-failed "
    r"\(Invalid Schnorr signature\)$"
)

TREZOR_VECTORS = namedtuple(  # pylint: disable=invalid-name
    "TREZOR_VECTORS",
    ["ALICE", "BOB", "CHARLIE"],
    defaults=[
        " ".join(["abandon"] * 11 + ["about"]),
        "legal winner thank year wave sausage worth useful legal winner thank yellow",
        "letter advice cage absurd amount doctor acoustic avoid letter advice cage above",
    ],
)

TEST_DATA = namedtuple(  # pylint: disable=invalid-name
    "TEST_DATA",
    [
        "TREZOR_VECTORS",
        "SATOSHIS",
        "SEQUENCE_FINAL",
        "FUNDING_SATS",
        "PAYMENT_SATS",
        "NO_WITNESS_ERROR_REGEX",
        "NO_SCRIPTSIG_ERROR_REGEX",
        "BAD_SIGNATURE_ERROR_REGEX",
        "EMPTY_WITNESS_ERROR_REGEX",
        "BAD_SCHNORR_ERROR_REGEX",
    ],
    defaults=[
        TREZOR_VECTORS(),
        SATOSHIS,
        SEQUENCE_FINAL,
        FUNDING_SATS,
        PAYMENT_SATS,
        NO_WITNESS_ERROR_REGEX,
        NO_SCRIPTSIG_ERROR_REGEX,
        BAD_SIGNATURE_ERROR_REGEX,
        EMPTY_WITNESS_ERROR_REGEX,
        BAD_SCHNORR_ERROR_REGEX,
    ],
)


class Coordinator(BitcoindClient):
    """Simple coordinator bound to some bitcoind ``Backend``.`"""

    def __init__(self, backend: Backend, wallet_name: str | None = None):
        super().__init__(
            backend.daemon.host,
            backend.daemon.port,
            backend.daemon.rpc_user,
            backend.daemon.rpc_password,
        )
        self.wallet_name = wallet_name
        self.wallets: list[str] = []
        self.backend = Backend(backend.daemon, client=self)

    @property
    def url(self) -> str:
        """Get wallet url by its own name"""
        return self.get_url(self.wallet_name)

    def account_path(self, address: str) -> str:
        """``<branch>/<index>`` of a wallet address"""
        return "/".join(self.get_address_info(address)["hdkeypath"].split("/")[-2:])

    def funded_psbt_v0(self, inputs: list, outputs: list, options: dict) -> str:
        """``walletcreatefundedpsbt`` as PSBTv0"""
        args = (inputs, outputs, 0, options, True, None, 0)
        return self.call("walletcreatefundedpsbt", *args)["psbt"]

    def get_url(self, name: str | None = None) -> str:
        """Get wallet url by some name."""
        base = f"http://{self._host}:{self._port}"
        return base if name is None else f"{base}/wallet/{name}"

    def get_wallet(self, name: str) -> "Coordinator":
        """Coordinator is a wallet client itself. Return it"""
        if name not in self.wallets:
            raise ValueError(f"Unknown wallet '{name}', expected one of {self.wallets}")
        return Coordinator(self.backend, name)

    def import_watchonly_wallets(self, names: list[str], requests: list[dict]):
        """Import a xpub from some signer."""
        for name, req in zip(names, requests, strict=True):
            if not req.get("desc"):
                raise ValueError("Expected descriptor field on request")
            request = {
                "desc": req["desc"],
                "active": req.get("active", True),
                "timestamp": req.get("timestamp", "now"),
                "range": req.get("range", [0, 10]),
            }
            self.wallets.append(name)
            wallet = self.get_wallet(name)
            create_wallet(wallet.backend, name, watchonly=True, descriptors=[request])


@dataclass
class Minikrux:
    """Minimal krux wallet built from a mnemonic with `src.krux.Wallet` and driven
    krux.tests.pages.create_ctx` and `krux.context.Context` on logged operations."""

    ctx: mock.MagicMock

    @classmethod
    def load_wallet(
        cls,
        mnemonic: str,
        policy=TYPE_SINGLESIG,
        network=None,
        script=P2PKH,
        *,
        account_index: int | None = 0,
    ) -> "Minikrux":
        """create a new krux device already logged in"""
        network = network or NETWORKS["regtest"]
        key = Key(
            mnemonic, policy, network, account_index=account_index, script_type=script
        )
        return cls(create_ctx(mock, [], Wallet(key)))

    @property
    def wallet(self) -> Wallet:
        """The wallet loaded on the device."""
        return self.ctx.wallet

    def customize_wallet(self, policy, network, script) -> "Minikrux":
        """Return some variant."""
        return Minikrux.load_wallet(
            self.wallet.key.mnemonic,
            policy,
            network,
            script,
            account_index=self.wallet.key.account_index,
        )

    def get_xpub(self) -> str:
        """Home > Extended Public Key > scan the XPUB QR code >> returns the xpub."""
        self.ctx.input.wait_for_fastnav_button = mock.MagicMock(side_effect=EXPORT_XPUB)
        with mock.patch("krux.pages.qr_view.SeedQRView") as shown:
            Home(self.ctx).public_key()
        return shown.call_args.kwargs["data"]

    def get_descriptor(self) -> str:
        """get_xpub > wrap it by its script type >> returns the descriptor."""
        key = self.wallet.key
        if key.policy_type != TYPE_SINGLESIG or key.script_type not in DESCRIPTORS:
            raise ValueError(f"No single-sig descriptor for {key.script_type!r}")
        descriptor = DESCRIPTORS[key.script_type] % self.get_xpub()
        if descriptor != self.wallet.descriptor.to_string():
            raise ValueError(f"Exported {descriptor} differs from the krux wallet")
        return checksum.add_checksum(descriptor)

    def get_pubkey(self, branch: int, index: int) -> bytes:
        """get_xpub > derive >> returns the pubkey at some branch/index."""
        xpub = self.get_xpub().split("]")[1]
        return bip32.HDKey.from_string(xpub).derive([branch, index]).key.sec()

    def screens(self) -> list[str]:
        """Warnings and review drawn centered by the last ``sign_psbt``."""
        drawn = self.ctx.display.draw_centered_text.call_args_list
        return [c.args[0] for c in drawn if not c.args[0].endswith(ELLIPSIS)]

    def sign_psbt(self, psbt: PSBT | str) -> str:
        """Home > Sign > PSBT > scan > review > sign to QR code >> returns the psbt."""
        data = psbt.to_string() if isinstance(psbt, PSBT) else psbt
        self.ctx.display.reset_mock()
        self.ctx.input.wait_for_button = mock.MagicMock(return_value=BUTTON_ENTER)
        self.ctx.input.wait_for_fastnav_button = mock.MagicMock(side_effect=APPROVE)
        scan = mock.patch.object(
            QRCodeCapture, "qr_capture_loop", return_value=(data, FORMAT_NONE)
        )
        with scan, mock.patch.object(Home, "display_qr_codes") as shown:
            Home(self.ctx).sign_psbt()
        return shown.call_args.args[0]  # PSBT


class SinglesigTest(IntegrationTest):
    """Hot ``core`` node plus a ``coordinator`` node with one wallet per signer"""

    signer_names = (ALICE, BOB)

    state: dict
    signers: dict[str, Minikrux]
    coordinator: Coordinator

    def __init__(self, *args, script_type=P2PKH, **kwargs):
        super().__init__(*args, **kwargs)
        self.script_type = script_type

    def set_test_params(self):
        """Declare the airgap signers and two listening ``bitcoin-core`` nodes"""
        self.state = {}

        vectors = TEST_DATA().TREZOR_VECTORS
        mnemonics = {
            name.lower(): mnemonic for name, mnemonic in vectors._asdict().items()
        }
        self.signers = self._make_signers(mnemonics, *self.signer_names)

        # Initialized nodes. The first one will be a hot wallet managed
        # by bornal itself. The second will be watchonly that can load
        # multiple wallets from xpub and can be signed from some signer
        # in `self.signers`
        self.add_backend("bitcoin-core", p2p_port=free_port())
        self.add_backend("bitcoin-core", p2p_port=free_port())

    def _make_signers(self, vectors: dict, *names):
        return {
            name: Minikrux.load_wallet(vectors[name], script=self.script_type)
            for name in names
        }

    def run_test(self):
        """Backends are up: one watch-only wallet per signer on the second node"""
        # first create the hot wallet
        create_wallet(self.backends[0])

        # now create a watchonly coordinator with two reference xpubs
        # emulating what people do with Sparrow (but without sparrow here)
        names = []
        requests = []
        for name, airgap in self.signers.items():
            names.append(name)
            requests.append({"desc": airgap.get_descriptor()})
        self.coordinator = Coordinator(self.backends[1])
        self.coordinator.import_watchonly_wallets(names, requests)


class MultisigTest(SinglesigTest):
    """Two distinct 2-of-2 wallets on one watch-only coordinator node."""

    signer_names = (ALICE, BOB, CHARLIE)

    descriptors: dict[str, str]

    def _make_signers(self, vectors: dict, *names):
        if self.script_type not in (P2SH, P2SH_P2WSH, P2WSH):
            raise RuntimeError(f"Multisig setup '{self.script_type}' not supported")
        mnemonics = {name: vectors[name] for name in names}
        signers = {
            name: Minikrux.load_wallet(
                mnemonic,
                policy=TYPE_MULTISIG,
                # Krux cannot load regtest multisig yet; testnet keys also sign regtest.
                network=NETWORKS["test"],
                script=self.script_type,
                # BIP45: all cosigners derive at the same path pinned on branch 0
                account_index=0,
            )
            for name, mnemonic in mnemonics.items()
        }
        self.descriptors = {
            ALICE_BOB: self._descriptor(signers, (ALICE, BOB)),
            BOB_CHARLIE: self._descriptor(signers, (BOB, CHARLIE)),
        }
        signers[ALICE].wallet.load(self.descriptors[ALICE_BOB], FORMAT_NONE)
        signers[BOB].wallet.load(self.descriptors[ALICE_BOB], FORMAT_NONE)
        signers[CHARLIE].wallet.load(self.descriptors[BOB_CHARLIE], FORMAT_NONE)
        return signers

    def _descriptor(self, signers, names):
        expressions = ",".join(
            signers[name].wallet.key.key_expression() + "/<0;1>/*" for name in names
        )
        multisig = f"sortedmulti(2,{expressions})"
        if self.script_type == P2SH:
            return f"sh({multisig})"
        if self.script_type == P2SH_P2WSH:
            return f"sh(wsh({multisig}))"
        if self.script_type == P2WSH:
            return f"wsh({multisig})"
        raise RuntimeError(f"Multisig setup '{self.script_type}' not supported")

    def run_test(self):
        """Import each distinct multisig descriptor once, on the second node."""
        create_wallet(self.backends[0])
        self.coordinator = Coordinator(self.backends[1])
        self.coordinator.import_watchonly_wallets(
            list(self.descriptors),
            [
                {"desc": checksum.add_checksum(descriptor)}
                for descriptor in self.descriptors.values()
            ],
        )
