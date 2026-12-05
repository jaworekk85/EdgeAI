import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pytest

from edge_ai.records.store import ResultStore
from edge_ai.reporting.adaptive import read_oracle_report
from edge_ai.reporting.comparison import load_stored_comparison


@pytest.mark.reference
def test_prepared_adaptive_cpu_matrix(request):
    prepared = request.config.getoption("--adaptive-prepared")
    if prepared is None:
        pytest.skip("opt in with --adaptive-prepared; no implicit downloads")
    workspace = Path(__file__).resolve().parents[1]
    started = perf_counter()
    completed = subprocess.run(
        [sys.executable, "scripts/run_adaptive_cpu.py", "run", "--workspace", str(workspace),
         "--prepared", prepared], capture_output=True, text=True, timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    paths = [Path(line) for line in completed.stdout.splitlines()
             if line.startswith(str(workspace / "results"))]
    oracles = [Path(line.removeprefix("Offline oracle: "))
               for line in completed.stdout.splitlines() if line.startswith("Offline oracle: ")]
    assert len(set(paths)) == 6 and len(oracles) == 2
    store = ResultStore(workspace)
    for path in paths:
        record = store.read(path)
        assert record.schema_version == 5
        assert record.timings.measured and record.memory.measured
        assert len(record.adaptive.frames) == 20
        assert record.energy.energy_j is None and record.adaptive.cold_energy.energy_j is None
        assert len(load_stored_comparison(store, path)) == 3
        summary = record.adaptive.summary()
        if record.config.adaptive.residency == "all":
            assert summary["active_loads"] == 0 and summary["maximum_residents"] == 2
        else:
            assert summary["maximum_residents"] == 1
    for path in oracles:
        data = read_oracle_report(workspace, path)
        assert data["analysis"]["measured"] is False
        assert data["analysis"]["kind"] == "offline_oracle"
    assert perf_counter() - started < 150  # Includes independent read/trace verification.
