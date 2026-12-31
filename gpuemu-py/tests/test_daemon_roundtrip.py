"""Live client<->daemon round-trip test.

This is the first test that actually starts the daemon and drives it through the
Python client. It guards the integration bugs that were invisible without a live
daemon: the connect/version-check recursion, base64 tensor encoding, and per-op
tolerance application.

Skips cleanly when pynng or the daemon binary are unavailable.
"""

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

pynng = pytest.importorskip("pynng")
from gpuemu.client import Client  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_daemon():
    env = os.environ.get("GPUEMU_DAEMON")
    if env and Path(env).exists():
        return env
    cands = [REPO_ROOT / "target" / prof / "gpuemu-daemon" for prof in ("release", "debug")]
    cands = [p for p in cands if p.exists()]
    if not cands:
        return None
    # Newest build wins (avoid a stale release binary shadowing a fresh debug one).
    return str(max(cands, key=lambda p: p.stat().st_mtime))


DAEMON = _find_daemon()
pytestmark = pytest.mark.skipif(DAEMON is None, reason="gpuemu-daemon binary not built")

# An identity op: output == input. Reference echoes its single input back.
REF_SCRIPT = """\
import base64, json, sys
import numpy as np
p = json.load(sys.stdin)
t = p["inputs"]["input"]
arr = np.frombuffer(base64.b64decode(t["data"]), dtype=np.dtype(t["dtype"])).reshape(t["shape"])
print(json.dumps({"shape": list(arr.shape), "dtype": str(arr.dtype),
                  "data": base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode()}))
"""

CONFIG = """\
[project]
name = "roundtrip-test"

[validation]
tolerances = { float32 = 1e-5 }

[[ops]]
name = "identity"
reference = "ref.py"
input_names = ["input"]
execution_mode = "client_side"
tolerances = { float32 = 0.5 }
"""


@pytest.fixture
def daemon():
    work = tempfile.mkdtemp(prefix="gpuemu-rt-")
    (Path(work) / "ref.py").write_text(REF_SCRIPT)
    (Path(work) / "gpuemu.toml").write_text(CONFIG)
    home = tempfile.mkdtemp(prefix="gpuemu-home-")
    sock = os.path.join(home, ".gpuemu", "gpuemu.sock")
    os.makedirs(os.path.join(home, ".gpuemu"), exist_ok=True)
    env = dict(os.environ, HOME=home)
    proc = subprocess.Popen([DAEMON], cwd=work, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # wait for readiness
    deadline = time.time() + 20
    ready = False
    while time.time() < deadline and proc.poll() is None:
        try:
            with Client(socket_path=sock, timeout_ms=1500) as c:
                c.ping()
                ready = True
                break
        except Exception:
            time.sleep(0.3)
    if not ready:
        proc.terminate()
        pytest.fail("daemon did not become ready")
    yield sock
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()


def test_ping(daemon):
    with Client(socket_path=daemon) as c:
        info = c.ping()
        assert info["protocol_version"] == 1


def test_validate_identity_pass_and_fail(daemon):
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    with Client(socket_path=daemon) as c:
        # exact echo -> pass
        r = c.validate_op("identity", {"input": x}, x)
        assert r.passed, r.failures
        assert r.error_stats is not None and r.error_stats["count"] == 12
        # perturbed beyond op tolerance (0.5) -> fail
        bad = x.copy()
        bad[0, 0] += 1.0
        r2 = c.validate_op("identity", {"input": x}, bad)
        assert not r2.passed


def test_op_tolerance_applied(daemon):
    # diff 0.1 is within the op tol (0.5) but exceeds the global tol (1e-5):
    # passing confirms per-op tolerances are honored.
    x = np.zeros((2, 2), dtype=np.float32)
    out = x + 0.1
    with Client(socket_path=daemon) as c:
        r = c.validate_op("identity", {"input": x}, out)
        assert r.passed, "per-op tolerance (0.5) should permit a 0.1 diff"


def test_lint_kernel(daemon):
    # Exercises the artifact path + the LintResults struct-variant serde fix.
    ptx = (
        ".version 7.0\n.target sm_80\n.address_size 64\n"
        ".visible .entry k(.param .u64 p) {\n"
        "    .reg .f32 %f<4>;\n"
        "    add.f32 %f1, %f1, %f1;\n"
        "    ret;\n"
        "}\n"
    )
    with Client(socket_path=daemon) as c:
        results = c.lint_kernel(ptx)
        assert results, "expected at least one lint result"
        m = results[0]["metrics"]
        assert m["register_count"] == 4
        assert results[0]["kernel_name"] == "k"


def test_get_test_batch_and_submit(daemon):
    schema = {
        "name": "identity",
        "dims": [{"name": "N", "candidates": [4, 8]}],
        "inputs": [{"name": "input", "dims": ["N"]}],
        "output": {"name": "out", "dims": ["N"]},
    }
    with Client(socket_path=daemon) as c:
        cases = c.get_test_batch("identity", count=4, seed=1,
                                 op_schema=schema, dtypes=["float32"])
        assert len(cases) == 4
        for case in cases:
            out = case["inputs"]["input"]  # identity kernel
            res = c.submit_output("identity", case["inputs"], out, case["seed"])
            assert res.passed


def test_client_failure_reproduces_exact_inputs(daemon):
    with Client(socket_path=daemon) as c:
        cases = c.get_test_batch("identity", count=2, seed=7)
        for case in cases:
            x = case["inputs"]["input"]
            result = c.submit_output("identity", case["inputs"], x + 2, case["seed"])
            assert not result.passed
            reproduced = c.reproduce(case["seed"])
            assert reproduced.result.repro_info is not None
            assert reproduced.result.repro_info.shape == case["shape"]
            assert reproduced.result.repro_info.layout.lower() == case["layout"]
            assert reproduced.result.repro_info.fuzz_config["seed"] == 7
            assert reproduced.inputs.keys() == case["inputs"].keys()
            for name, original in case["inputs"].items():
                actual = reproduced.inputs[name]
                assert actual.shape == original.shape
                assert actual.dtype == original.dtype
                assert actual.tobytes() == original.tobytes()


def test_client_failure_preserves_overrides_with_duplicate_case_seed(daemon):
    def schema(size):
        return {
            "name": "identity",
            "dims": [{"name": "N", "candidates": [size]}],
            "inputs": [{"name": "input", "dims": ["N"]}],
            "output": {"name": "out", "dims": ["N"]},
        }

    with Client(socket_path=daemon) as c:
        first = c.get_test_batch("identity", count=1, seed=7, op_schema=schema(3),
                                 dtypes=["float32"], value_distribution="boundary")[0]
        second = c.get_test_batch("identity", count=1, seed=7, op_schema=schema(5),
                                  dtypes=["float64"], value_distribution="regular")[0]
        assert first["seed"] == second["seed"]
        for case, distribution in [(first, "boundary"), (second, "regular")]:
            x = case["inputs"]["input"]
            # Passing output must not discard a case another client may submit.
            assert c.submit_output("identity", case["inputs"], x, case["seed"]).passed
            result = c.submit_output("identity", case["inputs"], x + 2, case["seed"])
            assert not result.passed
            reproduced = c.reproduce(case["seed"])
            assert reproduced.inputs["input"].tobytes() == x.tobytes()
            assert reproduced.inputs["input"].shape == x.shape
            assert reproduced.inputs["input"].dtype == x.dtype
            assert reproduced.result.repro_info.fuzz_config["value_distribution"] == distribution
        # Stored failures remain reproducible after their generation cache expires.
        c.get_test_batch("identity", count=257, seed=100, op_schema=schema(1), dtypes=["float32"])
        reproduced = c.reproduce(second["seed"])
        assert reproduced.inputs["input"].tobytes() == second["inputs"]["input"].tobytes()


def test_single_client_case_failure_reproduces(daemon):
    with Client(socket_path=daemon) as c:
        case = c.get_test_case("identity", seed=7)
        x = case["inputs"]["input"]
        result = c.submit_output("identity", case["inputs"], x + 2, case["seed"])
        assert not result.passed
        assert c.reproduce(case["seed"]).inputs["input"].tobytes() == x.tobytes()


def test_unassociated_submit_does_not_claim_generated_provenance(daemon):
    with Client(socket_path=daemon) as c:
        case = c.get_test_batch("identity", count=1, seed=7)[0]
        changed = {"input": case["inputs"]["input"] + 3}
        result = c.submit_output("identity", changed, changed["input"] + 2, case["seed"])
        assert not result.passed
        assert result.repro_info is None
        x = np.ones(3, dtype=np.float32)
        result = c.submit_output("identity", {"input": x}, x + 2, seed=123)
        assert not result.passed
        assert result.repro_info is None
