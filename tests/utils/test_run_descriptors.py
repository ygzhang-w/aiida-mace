from __future__ import annotations

import builtins
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from ase import Atoms
from ase.io import write
import numpy as np
import pytest

from aiida_mace.descriptor_protocol import build_descriptor_protocol
from aiida_mace.utils.run_descriptors import DescriptorPaths, main, run_descriptor_frames


class FakeDescriptorCalculator:
    model_type = "MACE"
    head = "Default"
    default_dtype = "float64"
    device = "cpu"
    models = [SimpleNamespace(num_interactions=2)]
    dtype = np.float64

    def get_descriptors(self, atoms, invariants_only=True, num_layers=-1):
        base = np.arange(len(atoms) * 4, dtype=self.dtype).reshape(len(atoms), 4)
        return base + float(atoms.positions[0, 0])


def protocol(
    n_frames: int = 2,
    *,
    num_layers: int = -1,
    default_dtype: str = "float64",
    model_hash: str = "a" * 64,
) -> dict:
    return build_descriptor_protocol(
        source_uuid="11111111-1111-1111-1111-111111111111",
        source_type="trajectory",
        source_stepids=list(range(n_frames)),
        atomic_numbers=[1, 8],
        model_uuid="22222222-2222-2222-2222-222222222222",
        model_hash=model_hash,
        invariants_only=True,
        num_layers=num_layers,
        device="cpu",
        default_dtype=default_dtype,
        head="Default",
    )


def frames() -> list[Atoms]:
    first = Atoms("HO", positions=[[0, 0, 0], [0, 0, 1]])
    second = first.copy()
    second.positions[0, 0] = 0.5
    return [first, second]


def test_runner_writes_dense_arrays_and_summary(tmp_path: Path) -> None:
    paths = DescriptorPaths.from_directory(tmp_path)
    summary = run_descriptor_frames(
        frames(), FakeDescriptorCalculator(), protocol(), paths, mace_version="1.2.3"
    )
    assert summary["status"] == "completed"
    assert summary["completed_frames"] == 2
    assert summary["n_atoms"] == 2
    assert summary["n_features"] == 4
    assert summary["num_layers_effective"] == 2
    assert summary["num_layers_requested"] == -1
    assert summary["protocol_version"] == 1
    assert summary["numpy_version"] == np.__version__
    assert summary["mace_version"] == "1.2.3"
    assert summary["source_uuid"] == "11111111-1111-1111-1111-111111111111"
    assert summary["source_type"] == "trajectory"
    assert summary["model_uuid"] == "22222222-2222-2222-2222-222222222222"
    assert summary["model_hash"] == "a" * 64
    assert summary["head_requested"] == summary["head_effective"] == "Default"
    assert summary["elapsed_time_seconds"] >= 0
    values = np.load(paths.descriptors, mmap_mode="r")
    assert isinstance(values, np.memmap)
    assert values.shape == (2, 2, 4)
    assert values[1, 0, 0] == 0.5
    assert np.load(paths.atomic_numbers).tolist() == [1, 8]
    assert np.load(paths.frame_indices).tolist() == [0, 1]
    assert np.load(paths.source_stepids).tolist() == [0, 1]


@pytest.mark.parametrize("dtype,name", [(np.float32, "float32"), (np.float64, "float64")])
def test_runner_preserves_floating_dtype(tmp_path: Path, dtype, name: str) -> None:
    calculator = FakeDescriptorCalculator()
    calculator.dtype = dtype
    calculator.default_dtype = name
    summary = run_descriptor_frames(
        frames(), calculator, protocol(default_dtype=name), DescriptorPaths.from_directory(tmp_path)
    )
    assert summary["descriptor_dtype"] == name
    assert np.load(tmp_path / "descriptors.npy").dtype == dtype


def test_runner_supports_one_frame_and_requested_layer_truncation(tmp_path: Path) -> None:
    summary = run_descriptor_frames(
        frames()[:1],
        FakeDescriptorCalculator(),
        protocol(1, num_layers=5),
        DescriptorPaths.from_directory(tmp_path),
    )
    assert summary["status"] == "completed"
    assert summary["num_layers_effective"] == 2
    assert np.load(tmp_path / "descriptors.npy").shape == (1, 2, 4)


@pytest.mark.parametrize(
    ("attribute", "value"),
    [("model_type", "BOTNet"), ("head", None), ("head", "Other")],
)
def test_runner_rejects_invalid_effective_calculator(
    tmp_path: Path, attribute: str, value
) -> None:
    calculator = FakeDescriptorCalculator()
    setattr(calculator, attribute, value)
    summary = run_descriptor_frames(
        frames(), calculator, protocol(), DescriptorPaths.from_directory(tmp_path)
    )
    assert summary["status"] == "failed"
    assert summary["failure_kind"] == "ERROR_MODEL_LOAD_FAILED"
    assert summary["completed_frames"] == 0


class ShapeDriftCalculator(FakeDescriptorCalculator):
    calls = 0

    def get_descriptors(self, atoms, invariants_only=True, num_layers=-1):
        self.calls += 1
        width = 4 if self.calls == 1 else 5
        return np.zeros((len(atoms), width), dtype=np.float64)


class BadOutputCalculator(FakeDescriptorCalculator):
    output = None

    def get_descriptors(self, atoms, invariants_only=True, num_layers=-1):
        return self.output


@pytest.mark.parametrize(
    "output",
    [
        np.zeros((2, 0), dtype=np.float64),
        np.zeros((2, 4), dtype=np.int64),
        np.full((2, 4), np.nan, dtype=np.float64),
    ],
)
def test_runner_rejects_invalid_descriptor_output(tmp_path: Path, output) -> None:
    calculator = BadOutputCalculator()
    calculator.output = output
    summary = run_descriptor_frames(
        frames(), calculator, protocol(), DescriptorPaths.from_directory(tmp_path)
    )
    assert summary["failure_kind"] == "ERROR_DESCRIPTOR_FAILED"
    assert summary["completed_frames"] == 0
    assert summary["failing_frame_index"] == 0


def test_runner_reports_shape_drift_at_second_frame(tmp_path: Path) -> None:
    summary = run_descriptor_frames(
        frames(), ShapeDriftCalculator(), protocol(), DescriptorPaths.from_directory(tmp_path)
    )
    assert summary["failure_kind"] == "ERROR_DESCRIPTOR_FAILED"
    assert summary["completed_frames"] == 1
    assert summary["failing_frame_index"] == 1


def test_runner_reports_chosen_frame_exception(tmp_path: Path) -> None:
    class RaisingCalculator(FakeDescriptorCalculator):
        calls = 0

        def get_descriptors(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("chosen frame failed")
            return super().get_descriptors(*args, **kwargs)

    summary = run_descriptor_frames(
        frames(), RaisingCalculator(), protocol(), DescriptorPaths.from_directory(tmp_path)
    )
    assert summary["failure_kind"] == "ERROR_DESCRIPTOR_FAILED"
    assert summary["completed_frames"] == 1
    assert summary["failing_frame_index"] == 1


def test_runner_reports_topology_mismatch(tmp_path: Path) -> None:
    bad_frames = frames()
    bad_frames[1] = Atoms("HH", positions=[[0, 0, 0], [0, 0, 1]])
    summary = run_descriptor_frames(
        bad_frames,
        FakeDescriptorCalculator(),
        protocol(),
        DescriptorPaths.from_directory(tmp_path),
    )
    assert summary["failure_kind"] == "ERROR_INPUT_READ_FAILED"
    assert not Path(tmp_path, "descriptors.npy").exists()


def test_runner_reports_atomic_order_mismatch(tmp_path: Path) -> None:
    bad_frames = frames()
    bad_frames[1] = Atoms("OH", positions=[[0, 0, 0], [0, 0, 1]])
    summary = run_descriptor_frames(
        bad_frames, FakeDescriptorCalculator(), protocol(), DescriptorPaths.from_directory(tmp_path)
    )
    assert summary["failure_kind"] == "ERROR_INPUT_READ_FAILED"


def test_runner_reports_post_processing_failure(tmp_path: Path, monkeypatch) -> None:
    paths = DescriptorPaths.from_directory(tmp_path)
    original_save = np.save

    def failing_save(path, *args, **kwargs):
        if Path(path) == paths.frame_indices:
            raise OSError("disk full")
        return original_save(path, *args, **kwargs)

    monkeypatch.setattr(np, "save", failing_save)
    summary = run_descriptor_frames(frames(), FakeDescriptorCalculator(), protocol(), paths)
    assert summary["failure_kind"] == "ERROR_INCOMPLETE_RUN"
    assert summary["completed_frames"] == 2


def _cli_files(tmp_path: Path) -> tuple[Path, Path, Path, dict]:
    model = tmp_path / "model.pt"
    model.write_bytes(b"model")
    digest = hashlib.sha256(b"model").hexdigest()
    requested = protocol(model_hash=digest)
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(requested), encoding="utf-8")
    configurations = tmp_path / "frames.xyz"
    write(configurations, frames())
    return model, protocol_path, configurations, requested


def test_module_import_does_not_import_mace(monkeypatch) -> None:
    module_name = "aiida_mace.utils.run_descriptors"
    original_module = sys.modules.pop(module_name)
    imported = builtins.__import__

    def reject_mace(name, *args, **kwargs):
        if name == "mace" or name.startswith("mace."):
            raise AssertionError("MACE imported at module import time")
        return imported(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_mace)
    importlib.import_module(module_name)
    sys.modules[module_name] = original_module


def test_main_rejects_topology_mismatch_before_mace_import(tmp_path: Path, monkeypatch) -> None:
    model, protocol_path, _, _ = _cli_files(tmp_path)
    bad_configurations = tmp_path / "bad.xyz"
    bad_frames = frames()
    bad_frames[1] = Atoms("HH", positions=[[0, 0, 0], [0, 0, 1]])
    write(bad_configurations, bad_frames)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delitem(sys.modules, "mace", raising=False)
    monkeypatch.delitem(sys.modules, "mace.calculators", raising=False)
    original_import = builtins.__import__

    def reject_mace(name, *args, **kwargs):
        if name == "mace" or name.startswith("mace."):
            raise AssertionError("MACE imported before topology validation")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_mace)

    exit_code = main(
        [
            "--protocol",
            str(protocol_path),
            "--model",
            str(model),
            "--configurations",
            str(bad_configurations),
        ]
    )
    assert exit_code == 1
    summary = json.loads((tmp_path / "run_summary.json").read_text())
    assert summary["failure_kind"] == "ERROR_INPUT_READ_FAILED"


@pytest.mark.parametrize("model_state", ["missing", "mismatch"])
def test_main_rejects_bad_model_before_calculator_import(
    tmp_path: Path, monkeypatch, model_state: str
) -> None:
    model, protocol_path, configurations, _ = _cli_files(tmp_path)
    if model_state == "missing":
        model.unlink()
    else:
        model.write_bytes(b"different")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delitem(sys.modules, "mace", raising=False)
    monkeypatch.delitem(sys.modules, "mace.calculators", raising=False)
    assert main(["--protocol", str(protocol_path), "--model", str(model), "--configurations", str(configurations)]) == 1
    summary = json.loads((tmp_path / "run_summary.json").read_text())
    assert summary["failure_kind"] == "ERROR_MODEL_LOAD_FAILED"


def _install_fake_mace(monkeypatch) -> None:
    mace = ModuleType("mace")
    calculators = ModuleType("mace.calculators")
    calculators.MACECalculator = lambda **kwargs: FakeDescriptorCalculator()
    mace.calculators = calculators
    monkeypatch.setitem(sys.modules, "mace", mace)
    monkeypatch.setitem(sys.modules, "mace.calculators", calculators)


def test_main_succeeds_with_fake_mace(tmp_path: Path, monkeypatch) -> None:
    model, protocol_path, configurations, _ = _cli_files(tmp_path)
    _install_fake_mace(monkeypatch)
    monkeypatch.chdir(tmp_path)
    assert main(["--protocol", str(protocol_path), "--model", str(model), "--configurations", str(configurations)]) == 0
    assert json.loads((tmp_path / "run_summary.json").read_text())["status"] == "completed"


def test_main_converts_unexpected_runner_exception(tmp_path: Path, monkeypatch) -> None:
    model, protocol_path, configurations, _ = _cli_files(tmp_path)
    _install_fake_mace(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        main.__globals__,
        "run_descriptor_frames",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("unexpected")),
    )
    assert main(["--protocol", str(protocol_path), "--model", str(model), "--configurations", str(configurations)]) == 1
    summary = json.loads((tmp_path / "run_summary.json").read_text())
    assert summary["failure_kind"] == "ERROR_DESCRIPTOR_FAILED"
