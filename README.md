# aiida-mace

AiiDA plugin for native [MACE](https://github.com/ACEsuit/mace) machine-learning interatomic potential workflows.

`aiida-mace` exposes MACE CLI tools and ASE-driven MACE runners as [AiiDA](https://www.aiida.net/) `CalcJob` and `WorkChain` plugins with typed `Data` nodes and full provenance tracking across dataset preparation, training, fine-tuning, evaluation, descriptor extraction, farthest-point sampling (FPS), model conversion/LAMMPS export, molecular dynamics, structural relaxation, and climbing-image NEB (CI-NEB).

## Prerequisites

From [`pyproject.toml`](pyproject.toml):

- **Python**: `>= 3.10`
- **AiiDA**: `aiida-core >= 2.7, < 3`
- **AiiDA profile and daemon**: An initialized AiiDA profile (`verdi profile list`, `verdi status`) and a running daemon (`verdi daemon start`) when submitting workflows asynchronously.
- **Core Python dependencies** (installed automatically): `ase >= 3.28, < 4`, `PyYAML >= 6, < 7`, `packaging >= 24, < 26`.

## Installation

`aiida-mace` is not yet published on PyPI. Install it from GitHub or a local clone into the Python environment that provides `aiida-core`.

### Install from GitHub

```bash
pip install "git+https://github.com/ygzhang-w/aiida-mace.git"
```

To target a specific branch such as `main` or `dev`:

```bash
pip install "git+https://github.com/ygzhang-w/aiida-mace.git@main"
```

### Install from a local clone

```bash
git clone https://github.com/ygzhang-w/aiida-mace.git
cd aiida-mace
pip install -e .
```

### Optional extras

[`pyproject.toml`](pyproject.toml) defines three optional dependency groups:

- `mace`: installs `mace-torch` (required in the execution environment for MACE jobs)
- `fpsample`: installs `fpsample >= 0.3.3, < 0.4`
- `dev`: installs `pytest >= 8, < 9` and `pytest-cov >= 5, < 7`

```bash
pip install -e ".[dev]"
pip install -e ".[mace,fpsample]"
```

Verify that AiiDA discovers the plugin entry points:

```bash
verdi plugin list aiida.data
verdi plugin list aiida.calculations
verdi plugin list aiida.parsers
verdi plugin list aiida.workflows
```

## Entry Points

All entry points below match [`pyproject.toml`](pyproject.toml).

### Data plugins (`aiida.data`)

| Entry point | Class | Description |
| --- | --- | --- |
| `mace.model` | `aiida_mace.data.model:MaceModelData` | Single-file MACE model storing SHA-256 hash and model/foundation/conversion metadata. |
| `mace.config` | `aiida_mace.data.config:MaceConfigData` | YAML or JSON MACE configuration file with parsed dictionary access. |
| `mace.descriptor` | `aiida_mace.data.descriptor:MaceDescriptorData` | Fixed-topology dense per-atom MACE descriptor arrays and metadata. |
| `mace.dataset` | `aiida_mace.data.dataset:MaceDatasetData` | Labeled `extxyz` dataset storing structure and property SHA-256 hashes. |

### Calculation plugins (`aiida.calculations`)

| Entry point | Class | Executable / Runner | Description |
| --- | --- | --- | --- |
| `mace.evaluate` | `aiida_mace.calculations.evaluate:EvaluateCalculation` | `mace_eval_configs` | Evaluate a MACE model on `extxyz` configurations. |
| `mace.foundation_fetch` | `aiida_mace.calculations.foundation_fetch:FoundationModelFetchCalculation` | Python (`fetch_foundation_model.py`) | Download a registered MACE foundation model (or custom URL) with license gating. |
| `mace.prepare_data` | `aiida_mace.calculations.prepare_data:PrepareDataCalculation` | `mace_prepare_data` | Convert XYZ datasets into sharded HDF5 files and dataset statistics. |
| `mace.finetuning_select` | `aiida_mace.calculations.finetuning_select:FineTuningSelectCalculation` | `mace_finetuning_select` | Select pretraining configurations via FPS or random sampling. |
| `mace.train` | `aiida_mace.calculations.train:TrainCalculation` | `mace_run_train` | Train or fine-tune a MACE model (single-process or MPI/SLURM distributed). |
| `mace.model_convert` | `aiida_mace.calculations.model_convert:ModelConvertCalculation` | `mace_convert_device` / `mace_select_head` / `mace_e3nn_cueq` / `mace_cueq_to_e3nn` | Convert device or backend (`e3nn` / `cueq`), or extract/list model heads. |
| `mace.lammps_export` | `aiida_mace.calculations.lammps_export:LammpsExportCalculation` | `mace_create_lammps_model` | Export a MACE model to LAMMPS (`libtorch` or `mliap`) format. |
| `mace.active_learning_md` | `aiida_mace.calculations.active_learning_md:ActiveLearningMDCalculation` | `mace_active_learning_md` | Run committee Langevin MD with uncertainty stopping. |
| `mace.plot_train` | `aiida_mace.calculations.plot_train:PlotTrainCalculation` | `mace_plot_train` | Plot training metrics from `*_train.txt` logs. |
| `mace.md` | `aiida_mace.calculations.md:MaceMdCalculation` | Python (`run_mace_md.py`) | ASE molecular dynamics (NVE, NVT, NPT; fresh or warm-start) with `MACECalculator`. |
| `mace.descriptors` | `aiida_mace.calculations.descriptors:MaceDescriptorsCalculation` | Python (`run_mace_descriptors.py`) | Evaluate dense per-atom descriptors for a `StructureData` or `TrajectoryData`. |
| `mace.neb` | `aiida_mace.calculations.neb:MaceNebCalculation` | Python (`run_mace_neb.py`) | ASE climbing-image NEB (CI-NEB) calculation with `MACECalculator`. |
| `mace.relax` | `aiida_mace.calculations.relax:MaceRelaxCalculation` | Python (`run_mace_relax.py`) | ASE ion and cell relaxation (`FrechetCellFilter` + `LBFGS`) with `MACECalculator`. |

### Parser plugins (`aiida.parsers`)

| Entry point | Class |
| --- | --- |
| `mace.eval_parser` | `aiida_mace.parsers.evaluate:EvalParser` |
| `mace.foundation_fetch_parser` | `aiida_mace.parsers.foundation_fetch:FoundationModelFetchParser` |
| `mace.prepare_data_parser` | `aiida_mace.parsers.prepare_data:PrepareDataParser` |
| `mace.finetuning_select_parser` | `aiida_mace.parsers.finetuning_select:FineTuningSelectParser` |
| `mace.model_convert_parser` | `aiida_mace.parsers.model_convert:ModelConvertParser` |
| `mace.train_parser` | `aiida_mace.parsers.train:TrainParser` |
| `mace.lammps_export_parser` | `aiida_mace.parsers.lammps_export:LammpsExportParser` |
| `mace.active_learning_md_parser` | `aiida_mace.parsers.active_learning_md:ActiveLearningMDParser` |
| `mace.plot_train_parser` | `aiida_mace.parsers.plot_train:PlotTrainParser` |
| `mace.md_parser` | `aiida_mace.parsers.md:MdParser` |
| `mace.descriptors_parser` | `aiida_mace.parsers.descriptors:MaceDescriptorsParser` |
| `mace.neb_parser` | `aiida_mace.parsers.neb:NebParser` |
| `mace.relax_parser` | `aiida_mace.parsers.relax:RelaxParser` |

### Workflow plugins (`aiida.workflows`)

| Entry point | Class | Description |
| --- | --- | --- |
| `mace.finetune` | `aiida_mace.workflows.finetune:MaceFineTuneWorkChain` | Compose foundation model resolution/fetch, optional pretraining selection, fine-tuning, and optional evaluation. |
| `mace.model_prepare` | `aiida_mace.workflows.model_prepare:MaceModelPrepareWorkChain` | Chain head selection, device conversion, backend conversion, and LAMMPS export. |
| `mace.fps_select` | `aiida_mace.workflows.fps_select:MaceFpsSelectWorkChain` | Compute or reuse descriptors, aggregate per-frame features, run FPS selection, and optionally materialize selected frames. |
| `mace.md_fps_select` | `aiida_mace.workflows.md_fps_select:MaceMdFpsSelectWorkChain` | Run one `mace.md` segment followed by nested `mace.fps_select`. |
| `mace.neb` | `aiida_mace.workflows.neb:MaceNebWorkChain` | Validate NEB band geometry, optionally interpolate intermediate images (`interpolate_neb_images`), and run `MaceNebCalculation`. |

> **Note on `mace.neb`:** `mace.neb` is registered in **both** `aiida.calculations` (`CalculationFactory("mace.neb")` → `MaceNebCalculation`) and `aiida.workflows` (`WorkflowFactory("mace.neb")` → `MaceNebWorkChain`). For `MaceNebWorkChain`, child calculation ports and scheduler options live under `builder.neb` (e.g., `builder.neb.code` and `builder.neb.metadata.options`), while `builder.metadata` holds only WorkChain metadata such as `label` and `description`.

## Code Registration

`aiida-mace` uses AiiDA `core.code.installed` codes registered on an existing AiiDA `Computer` (referred to below with the placeholder label `my-computer`).

### Python-runner CalcJobs (`mace.relax`, `mace.neb`, `mace.md`, `mace.descriptors`, `mace.foundation_fetch`)

These CalcJobs stage a bundled Python script into the working directory and execute it directly with a Python interpreter. Point `--filepath-executable` at the Python interpreter in the target environment (`mace-torch` and `ase` are required on the compute resource for `mace.relax`, `mace.neb`, `mace.md`, and `mace.descriptors`; `mace.foundation_fetch` uses the Python standard library):

```bash
verdi code create core.code.installed \
  --non-interactive \
  --label mace-relax \
  --computer my-computer \
  --filepath-executable /path/to/env/bin/python \
  --default-calc-job-plugin mace.relax \
  --no-with-mpi
```

Register codes for `mace.neb`, `mace.md`, `mace.descriptors`, or `mace.foundation_fetch` in the same way by updating `--label` and `--default-calc-job-plugin`. Note that `mace.relax`, `mace.neb`, `mace.md`, and `mace.descriptors` execute as a single Python process and reject `withmpi = True`.

### Upstream MACE CLI CalcJobs (`mace.train`, `mace.evaluate`, `mace.prepare_data`, `mace.finetuning_select`, `mace.model_convert`, `mace.lammps_export`, `mace.active_learning_md`, `mace.plot_train`)

These CalcJobs invoke the upstream MACE console script directly. Point `--filepath-executable` at the corresponding MACE executable on `my-computer`:

```bash
verdi code create core.code.installed \
  --non-interactive \
  --label mace-train \
  --computer my-computer \
  --filepath-executable /path/to/env/bin/mace_run_train \
  --default-calc-job-plugin mace.train \
  --no-with-mpi
```

For `mace.model_convert`, register a code pointing to the executable matching the selected `operation` (`mace_convert_device`, `mace_select_head`, `mace_e3nn_cueq`, or `mace_cueq_to_e3nn`).

Check all registered codes with:

```bash
verdi code list
```

## Minimal Examples

### Structure and cell relaxation (`mace.relax`)

Assuming a registered `my-computer` and `mace-relax@my-computer` code (created as shown above), and a local MACE model file at `/path/to/mace.model`:

```python
from aiida import load_profile
from aiida.engine import run_get_node
from aiida.orm import Float, Int, Str, StructureData, load_code
from aiida.plugins import CalculationFactory, DataFactory
from ase.build import bulk

load_profile()

MaceModelData = DataFactory("mace.model")
MaceRelaxCalculation = CalculationFactory("mace.relax")

builder = MaceRelaxCalculation.get_builder()
builder.code = load_code("mace-relax@my-computer")
builder.model = MaceModelData.from_local("/path/to/mace.model")
builder.structure = StructureData(ase=bulk("Cu", "fcc", a=3.6, cubic=True))
builder.fmax = Float(0.05)
builder.max_steps = Int(200)
builder.device = Str("cpu")
builder.metadata.options.resources = {
    "num_machines": 1,
    "num_mpiprocs_per_machine": 1,
}
builder.metadata.options.withmpi = False

results, node = run_get_node(builder)
summary = results["results"].get_dict()
print("Converged:", summary["converged"], "Energy (eV):", summary["energy"])
relaxed_atoms = results["final_structure"].get_ase()
```

For asynchronous execution through the AiiDA daemon (for example on a batch scheduler), use `submit(builder)` from `aiida.engine` and set `builder.metadata.options.queue_name` if required by your computer.

### Climbing-image NEB workflow (`mace.neb`)

When using `WorkflowFactory("mace.neb")` (`MaceNebWorkChain`), pass inputs and scheduler options on `builder.neb`:

```python
from aiida.engine import submit
from aiida.orm import Int, load_code
from aiida.plugins import WorkflowFactory

MaceNebWorkChain = WorkflowFactory("mace.neb")

builder = MaceNebWorkChain.get_builder()
builder.neb.code = load_code("mace-neb@my-computer")
builder.neb.model = model  # MaceModelData node
builder.neb.initial = initial_structure  # StructureData node
builder.neb.final = final_structure  # StructureData node
builder.neb.n_images = Int(3)
builder.neb.metadata.options.resources = {
    "num_machines": 1,
    "num_mpiprocs_per_machine": 1,
}
builder.neb.metadata.options.withmpi = False

workchain_node = submit(builder)
```

## Testing

With development dependencies installed (`pip install -e ".[dev]"`):

```bash
python -m pytest -m "not slow"
```

End-to-end smoke tests marked `slow` additionally require `mace-torch` (`pip install -e ".[dev,mace]"`), after which the full suite can be run with:

```bash
python -m pytest
```

## License

This project is licensed under the MIT License — see [`LICENSE`](LICENSE).
