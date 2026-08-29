"""Dry-run tests for MaceMdCalculation."""

from __future__ import annotations

import pytest
from aiida.orm import Bool, Dict, Float, Int, Str

from aiida_mace.data.model import MaceModelData


def test_md_dry_run_fresh(
    fixture_sandbox,
    generate_calc_job,
    md_python_code,
    tiny_model_file,
    tmp_path,
) -> None:
    """Fresh-start dry-run stages model, protocol, and helper scripts."""
    import json
    from aiida.orm import StructureData
    from ase.build import bulk

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    structure = StructureData(ase=atoms)

    model = MaceModelData(file=tiny_model_file)
    inputs = {
        "code": md_python_code,
        "model": model,
        "structure": structure,
        "integrator": Str("velocity_verlet"),
        "steps": Int(100),
        "timestep_fs": Float(1.0),
        "initial_temperature_K": Float(300.0),
        "integrator_parameters": Dict({}),
        "seed": Int(0),
        "device": Str("cpu"),
        "default_dtype": Str("float64"),
        "trajectory_interval": Int(10),
        "statistics_interval": Int(10),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    calc_info = generate_calc_job(fixture_sandbox, "mace.md", inputs)

    # Staged files
    staged = fixture_sandbox.get_content_list()
    assert "model.model" in staged
    assert "initial.extxyz" in staged
    assert "md_protocol.json" in staged
    assert "md_protocol.py" in staged
    assert "run_mace_md.py" in staged

    # Retrieve list
    assert "trajectory.extxyz" in calc_info.retrieve_list
    assert "statistics.jsonl" in calc_info.retrieve_list
    assert "final_state.extxyz" in calc_info.retrieve_list
    assert "run_summary.json" in calc_info.retrieve_list

    # withmpi is False
    assert calc_info.codes_info[0].withmpi is False

    with fixture_sandbox.open("md_protocol.json", "r") as handle:
        protocol = json.load(handle)
    assert protocol["model_uuid"] == str(model.uuid)


def test_md_dry_run_warm_start(
    fixture_sandbox,
    generate_calc_job,
    md_python_code,
    tiny_model_file,
    tmp_path,
) -> None:
    """Warm-start dry-run stages initial_state frame as initial.extxyz."""
    import numpy as np
    from aiida.orm import StructureData, TrajectoryData
    from ase.build import bulk

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    structure = StructureData(ase=atoms)

    # Build a one-frame TrajectoryData with velocities
    traj = TrajectoryData()
    n = len(atoms)
    positions = atoms.positions.reshape(1, n, 3).astype(float)
    cells = atoms.cell.array.reshape(1, 3, 3).astype(float)
    velocities = np.random.default_rng(0).standard_normal((1, n, 3))
    traj.set_trajectory(
        symbols=list(atoms.get_chemical_symbols()),
        positions=positions,
        stepids=np.array([0]),
        cells=cells,
        velocities=velocities,
        pbc=(True, True, True),
    )

    inputs = {
        "code": md_python_code,
        "model": MaceModelData(file=tiny_model_file),
        "initial_state": traj,
        "integrator": Str("velocity_verlet"),
        "steps": Int(50),
        "timestep_fs": Float(1.0),
        "integrator_parameters": Dict({}),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    calc_info = generate_calc_job(fixture_sandbox, "mace.md", inputs)

    staged = fixture_sandbox.get_content_list()
    assert "model.model" in staged
    assert "initial.extxyz" in staged
    assert "md_protocol.json" in staged
    assert "run_mace_md.py" in staged


def test_md_temperature_forbidden_for_nve(
    fixture_sandbox,
    generate_calc_job,
    md_python_code,
    tiny_model_file,
) -> None:
    """Temperature_K is forbidden for NVE and fails validation."""
    from aiida.orm import StructureData, Float
    from ase.build import bulk

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)

    inputs = {
        "code": md_python_code,
        "model": MaceModelData(file=tiny_model_file),
        "structure": StructureData(ase=atoms),
        "integrator": Str("velocity_verlet"),
        "steps": Int(10),
        "timestep_fs": Float(1.0),
        "integrator_parameters": Dict({}),
        "temperature_K": Float(300.0),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    with pytest.raises(Exception, match="temperature"):
        generate_calc_job(fixture_sandbox, "mace.md", inputs)


def test_md_warm_start_rejects_missing_velocities(
    fixture_sandbox,
    generate_calc_job,
    md_python_code,
    tiny_model_file,
    tmp_path,
) -> None:
    """Warm-start with TrajectoryData missing velocities raises ValueError."""
    import numpy as np
    from aiida.orm import TrajectoryData
    from ase.build import bulk

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    n = len(atoms)

    # Build TrajectoryData WITHOUT velocities
    traj = TrajectoryData()
    positions = atoms.positions.reshape(1, n, 3).astype(float)
    cells = atoms.cell.array.reshape(1, 3, 3).astype(float)
    traj.set_trajectory(
        symbols=list(atoms.get_chemical_symbols()),
        positions=positions,
        stepids=np.array([0]),
        cells=cells,
        velocities=np.zeros((1, n, 3)),  # zeros = no real velocities
        pbc=(True, True, True),
    )

    inputs = {
        "code": md_python_code,
        "model": MaceModelData(file=tiny_model_file),
        "initial_state": traj,
        "integrator": Str("velocity_verlet"),
        "steps": Int(50),
        "timestep_fs": Float(1.0),
        "integrator_parameters": Dict({}),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    with pytest.raises(ValueError, match="velocit"):
        generate_calc_job(fixture_sandbox, "mace.md", inputs)


def test_md_warm_start_rejects_nonfinite_velocities(
    fixture_sandbox,
    generate_calc_job,
    md_python_code,
    tiny_model_file,
    tmp_path,
) -> None:
    """Warm-start with non-finite velocities raises ValueError."""
    import numpy as np
    from aiida.orm import TrajectoryData
    from ase.build import bulk

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    n = len(atoms)

    # Build TrajectoryData with NaN velocities
    traj = TrajectoryData()
    positions = atoms.positions.reshape(1, n, 3).astype(float)
    cells = atoms.cell.array.reshape(1, 3, 3).astype(float)
    velocities = np.full((1, n, 3), float("nan"))
    traj.set_trajectory(
        symbols=list(atoms.get_chemical_symbols()),
        positions=positions,
        stepids=np.array([0]),
        cells=cells,
        velocities=velocities,
        pbc=(True, True, True),
    )

    inputs = {
        "code": md_python_code,
        "model": MaceModelData(file=tiny_model_file),
        "initial_state": traj,
        "integrator": Str("velocity_verlet"),
        "steps": Int(50),
        "timestep_fs": Float(1.0),
        "integrator_parameters": Dict({}),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    with pytest.raises(ValueError, match="velocit"):
        generate_calc_job(fixture_sandbox, "mace.md", inputs)


def test_md_parser_is_concrete(aiida_profile_clean, aiida_localhost) -> None:
    """MdParser.parse() is concrete and returns ERROR_MISSING_OUTPUT for empty retrieved."""
    from aiida.common import LinkType
    from aiida.orm import CalcJobNode, FolderData

    node = CalcJobNode(
        computer=aiida_localhost,
        process_type="aiida.calculations:mace.md",
    )
    node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
    node.set_option("output_filename", "mace-stdout.txt")
    node.store()

    retrieved = FolderData()
    retrieved.store()
    retrieved.base.links.add_incoming(
        node, link_type=LinkType.CREATE, link_label="retrieved"
    )

    from aiida_mace.parsers.md import MdParser

    parser = MdParser(node)
    result = parser.parse()
    # Must not raise TypeError from abstract parse(); must return a real exit code
    assert result is not None, "parse() must return an ExitCode, not None"
    assert result.status == 350, f"Expected exit code 350 (ERROR_MISSING_OUTPUT), got {result.status}"


def test_md_rejects_missing_required_input(aiida_profile_clean) -> None:
    """Inherited CalcJob validation rejects missing required inputs (e.g. resources)."""
    from aiida.plugins import CalculationFactory
    from aiida.engine.utils import instantiate_process
    from aiida.manage import get_manager

    process_class = CalculationFactory("mace.md")
    runner = get_manager().get_runner()
    # Constructing a CalcJob with no required inputs must fail at validation.
    # The CalcJob base validator (validate_calc_job) rejects missing 'resources'.
    with pytest.raises(ValueError, match="resources"):
        instantiate_process(runner, process_class)


def test_md_warm_start_converts_velocity_units(
    fixture_sandbox,
    generate_calc_job,
    md_python_code,
    tiny_model_file,
    tmp_path,
) -> None:
    """Warm-start converts velocities from Å/fs to Å/ASE_time."""
    import io as _io

    import ase.units
    import numpy as np
    from aiida.orm import TrajectoryData
    from ase.build import bulk
    from ase.io import read as ase_read

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    n = len(atoms)

    # Build TrajectoryData with known velocities (uniform 0.01 Å/fs)
    vel_fs = 0.01
    velocities = np.full((1, n, 3), vel_fs)
    traj = TrajectoryData()
    positions = atoms.positions.reshape(1, n, 3).astype(float)
    cells = atoms.cell.array.reshape(1, 3, 3).astype(float)
    traj.set_trajectory(
        symbols=list(atoms.get_chemical_symbols()),
        positions=positions,
        stepids=np.array([0]),
        cells=cells,
        velocities=velocities,
        pbc=(True, True, True),
    )

    inputs = {
        "code": md_python_code,
        "model": MaceModelData(file=tiny_model_file),
        "initial_state": traj,
        "integrator": Str("velocity_verlet"),
        "steps": Int(50),
        "timestep_fs": Float(1.0),
        "integrator_parameters": Dict({}),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    generate_calc_job(fixture_sandbox, "mace.md", inputs)

    # Read the staged initial.extxyz and check velocities
    with fixture_sandbox.open("initial.extxyz", "r") as f:
        content = f.read()
    staged_atoms = ase_read(_io.StringIO(content), format="extxyz")
    staged_vels = staged_atoms.get_velocities()

    # Public Å/fs -> ASE Å/ASE_time requires division by fs.
    expected = vel_fs / ase.units.fs
    np.testing.assert_allclose(staged_vels, expected, rtol=1e-5)


# ---------------------------------------------------------------------------
# Finding 1: NPT PBC validation
# ---------------------------------------------------------------------------

def test_md_npt_rejects_nonperiodic_structure(
    fixture_sandbox,
    generate_calc_job,
    md_python_code,
    tiny_model_file,
    tmp_path,
) -> None:
    """NPT integrator with non-periodic structure raises ValueError."""
    from aiida.orm import StructureData
    from ase import Atoms

    # Non-periodic H2 molecule
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], pbc=False)
    structure = StructureData(ase=h2)

    inputs = {
        "code": md_python_code,
        "model": MaceModelData(file=tiny_model_file),
        "structure": structure,
        "integrator": Str("mtk"),
        "steps": Int(10),
        "timestep_fs": Float(1.0),
        "temperature_K": Float(300),
        "pressure_GPa": Float(0),
        "integrator_parameters": Dict(dict={"tdamp_fs": 100.0, "pdamp_fs": 100.0}),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    with pytest.raises(ValueError, match="(?i)periodic|pbc"):
        generate_calc_job(fixture_sandbox, "mace.md", inputs)


# ---------------------------------------------------------------------------
# Finding 2: Warm-start provenance
# ---------------------------------------------------------------------------

def test_md_warm_start_records_continuation(
    fixture_sandbox,
    generate_calc_job,
    md_python_code,
    tiny_model_file,
    tmp_path,
) -> None:
    """Warm-start protocol JSON includes continuation.source and continuation.index."""
    import json
    import numpy as np
    from aiida.orm import TrajectoryData
    from ase.build import bulk

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    n = len(atoms)

    traj = TrajectoryData()
    positions = atoms.positions.reshape(1, n, 3).astype(float)
    cells = atoms.cell.array.reshape(1, 3, 3).astype(float)
    velocities = np.random.default_rng(0).standard_normal((1, n, 3))
    traj.set_trajectory(
        symbols=list(atoms.get_chemical_symbols()),
        positions=positions,
        stepids=np.array([0]),
        cells=cells,
        velocities=velocities,
        pbc=(True, True, True),
    )

    inputs = {
        "code": md_python_code,
        "model": MaceModelData(file=tiny_model_file),
        "initial_state": traj,
        "integrator": Str("velocity_verlet"),
        "steps": Int(50),
        "timestep_fs": Float(1.0),
        "integrator_parameters": Dict({}),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }

    generate_calc_job(fixture_sandbox, "mace.md", inputs)

    # Read the staged protocol JSON
    with fixture_sandbox.open("md_protocol.json", "r") as f:
        protocol = json.loads(f.read())

    continuation = protocol["initialization"]["continuation"]
    assert "source" in continuation
    assert "index" in continuation
    assert continuation["source"] == str(traj.uuid)


# ---------------------------------------------------------------------------
# Finding 9: Fresh NVE requires initial_temperature_K
# ---------------------------------------------------------------------------

def test_md_fresh_nve_requires_initial_temperature(
    fixture_sandbox,
    generate_calc_job,
    md_python_code,
    tiny_model_file,
    tmp_path,
) -> None:
    """Fresh NVE without initial_temperature_K raises ValueError."""
    from aiida.orm import StructureData
    from ase.build import bulk

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    structure = StructureData(ase=atoms)

    inputs = {
        "code": md_python_code,
        "model": MaceModelData(file=tiny_model_file),
        "structure": structure,
        "integrator": Str("velocity_verlet"),
        "steps": Int(10),
        "timestep_fs": Float(1.0),
        "integrator_parameters": Dict(dict={}),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
    }
    with pytest.raises(ValueError, match="initial_temperature_K"):
        generate_calc_job(fixture_sandbox, "mace.md", inputs)
