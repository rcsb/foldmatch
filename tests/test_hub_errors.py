"""P12 C2: Hugging Face Hub failures under huggingface_hub 1.x end in FoldMatch's one-line refusals.

huggingface_hub 1.x makes its requests with httpx and raises httpx's errors when a request fails past its retries (a
connection that drops during a download, a timeout, a proxy that refuses the request); they are not ``OSError``s, as
requests' errors (huggingface_hub before 1.0) were. The Hub calls that no FoldMatch check wraps (the aggregator
download of ``get_aggregator_model``, the ESM3 snapshot of ``data_root``) run inside the command-line refusal wrappers
where a command has one, which report such an error as a :class:`~foldmatch.errors.RefusalError` naming its type and
request; otherwise (``download-models``; ``load_foldmatch`` in ``fm-search query structure(s)``) the error reaches each
command-line tool's ``main()``, which reports it as the same one-line error (tests/test_download_models.py). The
checked Hub calls (``download-models``' forced downloads, the esm-codes and structure-code bundles) are tested with
their callers (tests/test_download_models.py, tests/test_scoring_system.py).

huggingface_hub 1.8.0 also ends a download of a file that is not cached, when the Hub cannot be reached, in a
``RuntimeError`` (its retry uses the shared client it has just closed): FoldMatch maps that error where it calls the Hub
(``ClosedClientTest`` here; the real Hub against an unreachable endpoint in tests/test_download_models.py).
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import httpx

import foldmatch
from foldmatch.cli import embedding, search
from foldmatch.errors import RefusalError, http_errors, hub_client_closed, one_line, refusal_message
from foldmatch.search import scoring_system as ss
from foldmatch.utils import model
from foldmatch.utils.esm import loaders

_URL = "https://huggingface.co/api/models/rcsb/rcsb-esm/revision/636acb420daf674df37ab0220f56061a5de2f169"


_CLOSED = "Cannot send a request, as the client has been closed."     # httpx's message


def _connect_error():
    return httpx.ConnectError("[Errno 8] nodename nor servname provided, or not known",
                              request=httpx.Request("GET", _URL))


class RefusalWrappersTest(unittest.TestCase):

    def test_an_unchecked_hub_call_in_a_refusal_wrapper(self):
        """fm-embedding's and fm-search's refusal wrappers around the aggregator download and the ESM3 snapshot (the
        Hub call itself mocked to fail): a RefusalError whose message is one line, the error as its cause."""
        calls = {"aggregator": (model, "hf_hub_download", model.get_aggregator_model),
                 "ESM3 snapshot": (loaders, "snapshot_download", loaders._esm_snapshot)}
        wrappers = {"fm-embedding": (embedding._as_refusals, ""), "fm-search": (search._refusals, ""),
                    "fm-search, a note": (lambda: search._refusals(note="Nothing was written."),
                                          " Nothing was written.")}
        expected = f"ConnectError: [Errno 8] nodename nor servname provided, or not known (GET {_URL})"
        for what, (owner, name, call) in calls.items():
            for label, (wrapper, note) in wrappers.items():
                error = _connect_error()
                with self.subTest(call=what, wrapper=label), mock.patch.object(owner, name, side_effect=error):
                    with self.assertRaises(RefusalError) as ctx, wrapper():
                        call()
                    self.assertEqual(str(ctx.exception), expected + note)
                    self.assertIs(ctx.exception.__cause__, error)

    def test_what_the_wrappers_still_pass_through(self):
        """Neither wrapper turns an exception of another kind into a refusal (a RuntimeError stays itself)."""
        for label, wrapper in {"fm-embedding": embedding._as_refusals, "fm-search": search._refusals}.items():
            with self.subTest(wrapper=label), self.assertRaises(RuntimeError), wrapper():
                raise RuntimeError("not a refusal")


class RefusalMessageTest(unittest.TestCase):

    def test_http_errors(self):
        self.assertEqual(http_errors(), (httpx.HTTPError,))

    def test_messages(self):
        from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
        from huggingface_hub.utils import hf_raise_for_status
        hub_error = HfHubHTTPError("500 Server Error: for url " + _URL,
                                   response=httpx.Response(500, request=httpx.Request("GET", _URL)))
        unauthorized = httpx.Response(401, request=httpx.Request("GET", _URL),
                                      headers={"X-Error-Message": "Invalid credentials in Authorization header"})
        with self.assertRaises(HfHubHTTPError) as ctx:
            hf_raise_for_status(unauthorized)            # huggingface_hub's own text: four lines, one blank
        self.assertEqual(str(ctx.exception).count("\n"), 3)
        not_cached = LocalEntryNotFoundError("Got: ConnectError: [Errno 61] Connection refused\nAn error happened "
                                             "while trying to locate the files on the Hub.")   # snapshot_download's
        launch = ValueError("run it as its own job. The command:\n    fm-search build sequences-index")
        cases = {
            "an httpx error": (_connect_error(), "ConnectError: [Errno 8] nodename nor servname provided, or not "
                                                 f"known (GET {_URL})"),
            "an httpx error without its request": (httpx.ReadTimeout("timed out"), "ReadTimeout: timed out"),
            "huggingface_hub's HTTP error (an OSError too)": (hub_error, str(hub_error)),
            "huggingface_hub's HTTP error over lines (a 401)": (
                ctx.exception, f"Client error '401 Unauthorized' for url '{_URL}' For more information check: "
                               "https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/401 Invalid credentials in "
                               "Authorization header"),
            "huggingface_hub's error over lines (not cached)": (
                not_cached, "Got: ConnectError: [Errno 61] Connection refused An error happened while trying to "
                            "locate the files on the Hub."),
            "an OSError": (OSError(28, "No space left on device"), "[Errno 28] No space left on device"),
            "a ValueError": (ValueError("refused"), "refused"),
            "FoldMatch's own message over lines, kept": (launch, str(launch)),
        }
        for label, (exc, expected) in cases.items():
            with self.subTest(case=label):
                self.assertEqual(refusal_message(exc), expected)

    def test_one_line(self):
        self.assertEqual(one_line("  a  b \n\n  c\r\nd  "), "a  b c d")
        self.assertEqual(one_line(ValueError("x\ny")), "x y")
        self.assertEqual(one_line("one line"), "one line")

    def test_nothing_is_imported_without_httpx(self):
        """In a process that never imported httpx, no httpx error can exist: http_errors() is empty and imports
        nothing, so the command-line tools do not import httpx to report an error."""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(foldmatch.__file__).resolve().parents[1]) + os.pathsep + env.get("PYTHONPATH", "")
        code = ("import json, sys\nfrom foldmatch.errors import http_errors, refusal_message\n"
                "print(json.dumps([list(http_errors()), refusal_message(ValueError('x')), 'httpx' in sys.modules]))")
        run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr[-3000:])
        self.assertEqual(json.loads(run.stdout), [[], "x", False])


class ClosedClientTest(unittest.TestCase):
    """huggingface_hub 1.8.0 closes its shared httpx client on a connection error and retries on it, so a Hub that
    cannot be reached ends a download of a file that is not cached in httpx's closed-client ``RuntimeError``
    (tests/test_download_models.py runs the real Hub against an unreachable endpoint). Each FoldMatch call of the Hub
    that serves a missing file reports it as the Hub being unreachable; any other ``RuntimeError`` stays itself."""

    def test_hub_client_closed(self):
        self.assertTrue(hub_client_closed(RuntimeError(_CLOSED)))
        self.assertFalse(hub_client_closed(RuntimeError("another runtime error")))
        self.assertFalse(hub_client_closed(ValueError(_CLOSED)))

    def test_each_hub_call_maps_it(self):
        system = ss.get(ss.DEFAULT_ESM_CODES)
        unreachable = (r"not in the Hugging Face cache and could not be downloaded "
                       r"\(the Hugging Face Hub is unreachable\)")
        calls = {
            "aggregator, download-models": (model, "hf_hub_download", model.download_aggregator_weights,
                                            FileNotFoundError, "aggregator weights .* " + unreachable),
            "aggregator, get_aggregator_model": (model, "hf_hub_download", model.get_aggregator_model,
                                                 FileNotFoundError, "aggregator weights .* " + unreachable),
            "ESM3, download-models": (loaders, "snapshot_download", loaders.download_esm3_snapshot,
                                      FileNotFoundError, "ESM3 snapshot .* " + unreachable),
            "ESM3, data_root": (loaders, "snapshot_download", loaders._esm_snapshot,
                                FileNotFoundError, "ESM3 snapshot .* " + unreachable),
            "esm-codes bundle": (model, "hf_hub_download", lambda: model.get_esm_codes_bundle(system),
                                 ss.BundleUnavailableError, "is not in the Hugging Face cache .* and the Hugging Face "
                                                            "Hub is unreachable"),
        }
        self.enterContext(mock.patch.object(model.hf_constants, "HF_HUB_OFFLINE", False))   # online, as it happens
        self.enterContext(mock.patch.object(loaders, "try_to_load_from_cache", return_value=None))
        for label, (owner, name, call, error, message) in calls.items():
            with self.subTest(call=label):
                closed = RuntimeError(_CLOSED)
                with mock.patch.object(owner, name, side_effect=closed), \
                        self.assertRaisesRegex(error, message) as ctx:
                    call()
                self.assertIs(ctx.exception.__cause__, closed)
                other = RuntimeError("another runtime error")
                with mock.patch.object(owner, name, side_effect=other), self.assertRaises(RuntimeError) as ctx:
                    call()
                self.assertIs(ctx.exception, other)


if __name__ == "__main__":
    unittest.main()
