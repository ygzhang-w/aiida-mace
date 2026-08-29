"""Finite-choice values used by aiida-mace."""

from __future__ import annotations

from enum import Enum
from typing import TypeVar

try:
    from enum import StrEnum as _StrEnum
except ImportError:

    class _StrEnum(str, Enum):
        """Python 3.10 compatible StrEnum replacement."""

        def __str__(self) -> str:
            return self.value


class StringEnum(_StrEnum):
    """Base class for string-valued enums serialized as plain strings."""


EnumT = TypeVar("EnumT", bound=StringEnum)


def coerce_enum(enum_cls: type[EnumT], value: str | EnumT) -> EnumT:
    """Coerce a string or enum instance into a finite-choice enum."""
    if isinstance(value, enum_cls):
        return value
    try:
        return enum_cls(value)
    except ValueError as exc:
        allowed = ", ".join(member.value for member in enum_cls)
        raise ValueError(f"Invalid value {value!r} for {enum_cls.__name__}. Allowed values: {allowed}") from exc


class CommandFamily(StringEnum):
    TRAINING = "training"
    EVALUATION = "evaluation"
    PREPROCESSING = "preprocessing"
    SELECTION = "selection"
    CONVERSION = "conversion"
    EXPORT = "export"
    MD = "md"
    DIAGNOSTICS = "diagnostics"


class ModelType(StringEnum):
    BOTNET = "BOTNet"
    MACE = "MACE"
    SCALE_SHIFT_MACE = "ScaleShiftMACE"
    POLAR_MACE = "PolarMACE"
    MACELES = "MACELES"
    SCALE_SHIFT_BOTNET = "ScaleShiftBOTNet"
    ATOMIC_DIPOLES_MACE = "AtomicDipolesMACE"
    ATOMIC_DIELECTRIC_MACE = "AtomicDielectricMACE"
    ENERGY_DIPOLES_MACE = "EnergyDipolesMACE"


class LossType(StringEnum):
    EF = "ef"
    WEIGHTED = "weighted"
    FORCES_ONLY = "forces_only"
    VIRIALS = "virials"
    STRESS = "stress"
    DIPOLE = "dipole"
    DIPOLE_POLAR = "dipole_polar"
    HUBER = "huber"
    UNIVERSAL = "universal"
    ENERGY_FORCES_DIPOLE = "energy_forces_dipole"
    L1L2_ENERGY_FORCES = "l1l2energyforces"


class SubselectType(StringEnum):
    FPS = "fps"
    RANDOM = "random"


class FilteringType(StringEnum):
    NONE = "none"
    COMBINATIONS = "combinations"
    EXCLUSIVE = "exclusive"
    INCLUSIVE = "inclusive"


class Device(StringEnum):
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"
    XPU = "xpu"


class DType(StringEnum):
    FLOAT32 = "float32"
    FLOAT64 = "float64"


class ConversionBackend(StringEnum):
    E3NN_TO_CUEQ = "e3nn_to_cueq"
    CUEQ_TO_E3NN = "cueq_to_e3nn"
    E3NN_TO_OEQ = "e3nn_to_oeq"
    OEQ_TO_E3NN = "oeq_to_e3nn"
    E3NN_TO_HYBRID = "e3nn_to_hybrid"
    DEVICE = "device"
    HEAD = "head"


class FoundationFamily(StringEnum):
    MACE_MP = "mace_mp"
    MACE_MPA = "mace_mpa"
    MACE_OMAT = "mace_omat"
    MACE_MATPES = "mace_matpes"
    MACE_MH = "mace_mh"
    MACE_OFF = "mace_off"
    MACE_POLAR = "mace_polar"
    MACE_OMOL = "mace_omol"


class Launcher(StringEnum):
    SLURM = "slurm"
    TORCHRUN = "torchrun"
    MPI = "mpi"
    NONE = "none"


class DescriptorAggregation(StringEnum):
    MEAN = "mean"
    PER_ELEMENT_MEAN = "per_element_mean"


class LammpsFormat(StringEnum):
    LIBTORCH = "libtorch"
    MLIAP = "mliap"


class Scaling(StringEnum):
    STD = "std_scaling"
    RMS_FORCES = "rms_forces_scaling"
    NO = "no_scaling"


class Optimizer(StringEnum):
    ADAM = "adam"
    ADAMW = "adamw"
    SCHEDULEFREE = "schedulefree"


class Gate(StringEnum):
    SILU = "silu"
    TANH = "tanh"
    ABS = "abs"
    NONE = "None"


class RadialType(StringEnum):
    BESSEL = "bessel"
    GAUSSIAN = "gaussian"
    CHEBYSHEV = "chebyshev"


class DistanceTransform(StringEnum):
    NONE = "None"
    AGNESI = "Agnesi"
    SOFT = "Soft"


class ErrorTable(StringEnum):
    PER_ATOM_RMSE = "PerAtomRMSE"
    TOTAL_RMSE = "TotalRMSE"
    PER_ATOM_RMSE_STRESS_VIRIALS = "PerAtomRMSEstressvirials"
    PER_ATOM_MAE_STRESS_VIRIALS = "PerAtomMAEstressvirials"
    PER_ATOM_MAE = "PerAtomMAE"
    TOTAL_MAE = "TotalMAE"
    DIPOLE_RMSE = "DipoleRMSE"
    DIPOLE_MAE = "DipoleMAE"
    DIPOLE_POLAR_RMSE = "DipolePolarRMSE"
    ENERGY_DIPOLE_RMSE = "EnergyDipoleRMSE"


class InteractionBlock(StringEnum):
    REAL_AGNOSTIC_RESIDUAL = "RealAgnosticResidualInteractionBlock"
    REAL_AGNOSTIC_ATT_RESIDUAL = "RealAgnosticAttResidualInteractionBlock"
    REAL_AGNOSTIC = "RealAgnosticInteractionBlock"
    REAL_AGNOSTIC_DENSITY = "RealAgnosticDensityInteractionBlock"
    REAL_AGNOSTIC_DENSITY_RESIDUAL = "RealAgnosticDensityResidualInteractionBlock"
    REAL_AGNOSTIC_RESIDUAL_NONLINEAR = "RealAgnosticResidualNonLinearInteractionBlock"


class InteractionBlockFirst(StringEnum):
    REAL_AGNOSTIC_RESIDUAL = "RealAgnosticResidualInteractionBlock"
    REAL_AGNOSTIC = "RealAgnosticInteractionBlock"
    REAL_AGNOSTIC_DENSITY = "RealAgnosticDensityInteractionBlock"
    REAL_AGNOSTIC_DENSITY_RESIDUAL = "RealAgnosticDensityResidualInteractionBlock"
    REAL_AGNOSTIC_RESIDUAL_NONLINEAR = "RealAgnosticResidualNonLinearInteractionBlock"


class FilterTypePt(StringEnum):
    NONE = "none"
    COMBINATIONS = "combinations"
    INCLUSIVE = "inclusive"
    EXCLUSIVE = "exclusive"

class RetrievePolicy(StringEnum):
    """Retrieve policy controlling which files a CalcJob brings back."""

    MINIMAL = "minimal"
    STANDARD = "standard"
    FULL = "full"
