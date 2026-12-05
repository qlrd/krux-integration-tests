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

from embit.descriptor import checksum
from embit.networks import NETWORKS
from embit.psbt import PSBT

from krux.input import BUTTON_ENTER, BUTTON_PAGE
from krux.key import Key, P2PKH, TYPE_SINGLESIG
from krux.pages.home_pages.home import Home
from krux.pages.qr_capture import QRCodeCapture
from krux.qr import FORMAT_NONE
from krux.settings import ELLIPSIS
from krux.wallet import Wallet

from pages import create_ctx

__all__ = ("TEST_DATA", "TREZOR_VECTORS", "Coordinator", "Minikrux", "SinglesigTest")

SATOSHIS = 100_000_000
SEQUENCE_FINAL = 0xFFFFFFFF
FUNDING_SATS = 150_000_123
PAYMENT_SATS = 100_000_017
NO_WITNESS_ERROR_REGEX = (
    r"^(?:mandatory|mempool)-script-verify-flag-failed "
    r"\(Witness program hash mismatch\)$"
)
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

TREZOR_VECTORS = namedtuple(  # pylint: disable=invalid-name
    "TREZOR_VECTORS",
    ["ALICE", "BOB"],
    defaults=[
        " ".join(["abandon"] * 11 + ["about"]),
        " ".join(["zoo"] * 11 + ["wrong"]),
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
        "BAD_SIGNATURE_ERROR_REGEX",
    ],
    defaults=[
        TREZOR_VECTORS(),
        SATOSHIS,
        SEQUENCE_FINAL,
        FUNDING_SATS,
        PAYMENT_SATS,
        NO_WITNESS_ERROR_REGEX,
        BAD_SIGNATURE_ERROR_REGEX,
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
    """An airgap Krux wallet built from a mnemonic based on `create_ctx` mocker
    from `krux.tests.pages` and `krux.context.Context`."""

    ctx: mock.MagicMock

    @classmethod
    def load_wallet(
        cls,
        mnemonic: str,
        policy=TYPE_SINGLESIG,
        network=None,
        script=P2PKH,
    ) -> "Minikrux":
        """create a new krux device already logged in"""
        network = network or NETWORKS["regtest"]
        key = Key(mnemonic, policy, network, script_type=script)
        return cls(create_ctx(mock, [], Wallet(key)))

    @property
    def wallet(self) -> Wallet:
        """The wallet loaded on the device."""
        return self.ctx.wallet

    def customize_wallet(self, policy, network, script) -> "Minikrux":
        """Return some variant."""
        return Minikrux.load_wallet(self.wallet.key.mnemonic, policy, network, script)

    def get_descriptor(self) -> str:
        """Get the wallet/signer xpub descriptor."""
        return checksum.add_checksum(self.wallet.descriptor.to_string())

    def get_pubkey(self, branch: int, index: int) -> bytes:
        """Get the pubkey at some branch/index."""
        return self.wallet.key.account.derive([branch, index]).key.sec()

    def screens(self) -> list[str]:
        """Warnings and review drawn centered by the last ``sign_psbt``."""
        drawn = self.ctx.display.draw_centered_text.call_args_list
        return [c.args[0] for c in drawn if not c.args[0].endswith(ELLIPSIS)]

    def sign_psbt(self, psbt: PSBT | str) -> str:
        """Home > Sign > PSBT: scan, review and sign to QR code. Return the
        exported PSBT."""
        data = psbt.to_string() if isinstance(psbt, PSBT) else psbt
        self.ctx.display.reset_mock()
        self.ctx.input.wait_for_button = mock.MagicMock(return_value=BUTTON_ENTER)
        self.ctx.input.wait_for_fastnav_button = mock.MagicMock(side_effect=APPROVE)
        scan = mock.patch.object(
            QRCodeCapture, "qr_capture_loop", return_value=(data, FORMAT_NONE)
        )
        with scan, mock.patch.object(Home, "display_qr_codes") as shown:
            Home(self.ctx).sign_psbt()
        return shown.call_args.args[0]


class SinglesigTest(IntegrationTest):
    """Hot ``core`` node plus a ``coordinator`` node with one wallet per signer"""

    state: dict
    signers: dict[str, Minikrux]
    coordinator: Coordinator

    def __init__(self, *args, script_type=P2PKH, **kwargs):
        super().__init__(*args, **kwargs)
        self.script_type = script_type

    def set_test_params(self):
        """Declare the airgap signers and two listening ``bitcoin-core`` nodes"""
        self.state = {}

        # Prepare some 'airgap' wallets (regtest only)
        vectors = TEST_DATA().TREZOR_VECTORS
        self.signers = {
            "alice": Minikrux.load_wallet(vectors.ALICE, script=self.script_type),
            "bob": Minikrux.load_wallet(vectors.BOB, script=self.script_type),
        }

        # Initialized nodes. The first one will be a hot wallet managed
        # by bornal itself. The second will be watchonly that can load
        # multiple wallets from xpub and can be signed from some signer
        # in `self.signers`
        self.add_backend("bitcoin-core", p2p_port=free_port())
        self.add_backend("bitcoin-core", p2p_port=free_port())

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
