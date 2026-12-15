"""P12 C2, macOS: torch and FAISS in one process through the API.

The faiss-cpu and torch wheels each bundle a libomp on macOS, and the second one aborts the process when it starts
(OMP Error #15) unless ``KMP_DUPLICATE_LIB_OK`` is set. ``import foldmatch`` sets it there (with ``KMP_INIT_AT_FORK``,
both to scikit-learn's values) next to its ``OMP_NUM_THREADS`` default; before, only the command-line tools had it,
from scikit-learn through Lightning. Checked in a fresh process that imports foldmatch, then torch and FAISS, and never
scikit-learn, with none of the three variables set. The suite runs on Linux in CI, so this test runs only on a Mac.
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import foldmatch

_KMP = ("KMP_DUPLICATE_LIB_OK", "KMP_INIT_AT_FORK", "OMP_NUM_THREADS")

_PROBE = """
import json, os, sys
import foldmatch
assert foldmatch.__file__ == sys.argv[1], foldmatch.__file__
import torch
import faiss
import numpy as np

a = torch.arange(64 * 64, dtype=torch.float32).reshape(64, 64) / 4096
product = float((a @ a.T).sum())
rng = np.random.default_rng(0)
vectors = rng.standard_normal((2000, 32)).astype(np.float32)
index = faiss.IndexFlatIP(32)
index.add(vectors)
_, ids = index.search(vectors[:100], 5)
print(json.dumps({"env": {k: os.environ.get(k) for k in %r},
                  "product": product, "self_hits": int((ids[:, 0] == np.arange(100)).sum()),
                  "sklearn": "sklearn" in sys.modules, "lightning": "lightning" in sys.modules}))
""" % (_KMP,)


@unittest.skipUnless(sys.platform == "darwin", "macOS only: two libomp runtimes (torch's, FAISS's) in one process")
class TorchAndFaissThroughTheApiTest(unittest.TestCase):

    def test_import_foldmatch_then_torch_and_faiss(self):
        env = {k: v for k, v in os.environ.items() if k not in _KMP}
        src = str(Path(foldmatch.__file__).resolve().parents[1])
        env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
        run = subprocess.run([sys.executable, "-c", _PROBE, foldmatch.__file__], env=env, capture_output=True,
                             text=True, timeout=600)
        self.assertNotIn("OMP: Error #15", run.stderr)
        self.assertEqual(run.returncode, 0, run.stderr[-3000:])
        result = json.loads(run.stdout.strip().splitlines()[-1])
        # foldmatch's defaults, with nothing else to set them: neither scikit-learn nor Lightning was imported
        self.assertEqual(result["env"], {"KMP_DUPLICATE_LIB_OK": "True", "KMP_INIT_AT_FORK": "FALSE",
                                         "OMP_NUM_THREADS": "1"})
        self.assertFalse(result["sklearn"] or result["lightning"], result)
        self.assertEqual(result["self_hits"], 100)
        self.assertGreater(result["product"], 0)


if __name__ == "__main__":
    unittest.main()
