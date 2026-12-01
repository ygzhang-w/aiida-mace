"""AiiDA CalcJobs for MACE commands."""

from __future__ import annotations

from aiida_mace.calculations.active_learning_md import ActiveLearningMDCalculation
from aiida_mace.calculations.evaluate import EvaluateCalculation
from aiida_mace.calculations.finetuning_select import FineTuningSelectCalculation
from aiida_mace.calculations.foundation_fetch import FoundationModelFetchCalculation
from aiida_mace.calculations.lammps_export import LammpsExportCalculation
from aiida_mace.calculations.model_convert import ModelConvertCalculation
from aiida_mace.calculations.plot_train import PlotTrainCalculation
from aiida_mace.calculations.prepare_data import PrepareDataCalculation
from aiida_mace.calculations.train import TrainCalculation
from aiida_mace.calculations.md import MaceMdCalculation
from aiida_mace.calculations.descriptors import MaceDescriptorsCalculation
from aiida_mace.calculations.neb import MaceNebCalculation
from aiida_mace.calculations.relax import MaceRelaxCalculation

__all__ = [
    "ActiveLearningMDCalculation",
    "EvaluateCalculation",
    "FineTuningSelectCalculation",
    "FoundationModelFetchCalculation",
    "LammpsExportCalculation",
    "ModelConvertCalculation",
    "PlotTrainCalculation",
    "PrepareDataCalculation",
    "TrainCalculation",
    "MaceMdCalculation",
    "MaceDescriptorsCalculation",
    "MaceNebCalculation",
    "MaceRelaxCalculation",
]
