import subprocess
import sys
from pathlib import Path

import pytest

from edge_ai.records.store import ResultStore
from edge_ai.reporting.comparison import load_stored_comparison


@pytest.mark.reference
def test_prepared_conditions_cpu_matrix(request, capsys):
    prepared = request.config.getoption("--conditions-prepared")
    if prepared is None:
        pytest.skip("opt in with --conditions-prepared; no implicit downloads")
    workspace = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, "scripts/run_conditions_cpu.py", "--workspace", str(workspace),
         "--prepared", prepared], capture_output=True, text=True, timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    paths = [Path(line) for line in completed.stdout.splitlines()
             if line.startswith(str(workspace / "results"))]
    assert len(set(paths)) == 9
    assert "all input fingerprints reverified" in completed.stdout
    store = ResultStore(workspace)
    observations = {}
    for path in paths:
        record = store.read(path)
        assert record.schema_version == 6 and record.config.observe_conditions
        assert record.timings.measured and record.memory.measured
        assert record.energy.energy_j is None and len(record.adaptive.frames) == 20
        conditions = record.config.workload.conditions
        profile = "scheduled" if any(c.schedule for c in conditions) else (
            "static" if conditions else "clean"
        )
        current = tuple(f.observation for f in record.adaptive.frames)
        if profile in observations:
            assert current == observations[profile]
        observations[profile] = current
        for frame in record.adaptive.frames:
            assert sum(s.kind == "signals" for s in frame.stages) == 1
            executed = {s.variant_id for s in frame.inferences}
            assert (frame.signals.disagreement is not None) == (
                {record.config.adaptive.small_id, record.config.adaptive.large_id} <= executed
            )
    assert {key for key in observations} == {"clean", "static", "scheduled"}
    assert [o.tensor_sha256 for o in observations["clean"][:5]] == [
        o.tensor_sha256 for o in observations["scheduled"][:5]
    ]
    with pytest.raises(ValueError, match="conditions"):
        load_stored_comparison(store, paths[0])
    assert len(load_stored_comparison(store, paths[0], allow_mismatch=True)) == 9
    assert "conditions" in capsys.readouterr().out
