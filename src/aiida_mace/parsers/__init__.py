"""AiiDA parsers for MACE commands."""

from __future__ import annotations

from aiida_mace.parsers.active_learning_md import ActiveLearningMDParser
from aiida_mace.parsers.descriptors import MaceDescriptorsParser
from aiida_mace.parsers.evaluate import EvalParser
from aiida_mace.parsers.finetuning_select import FineTuningSelectParser
from aiida_mace.parsers.foundation_fetch import FoundationModelFetchParser
from aiida_mace.parsers.lammps_export import LammpsExportParser
from aiida_mace.parsers.model_convert import ModelConvertParser
from aiida_mace.parsers.plot_train import PlotTrainParser
from aiida_mace.parsers.prepare_data import PrepareDataParser
from aiida_mace.parsers.train import TrainParser

__all__ = ["ActiveLearningMDParser", "EvalParser", "FineTuningSelectParser", "FoundationModelFetchParser", "LammpsExportParser", "MaceDescriptorsParser", "ModelConvertParser", "PlotTrainParser", "PrepareDataParser", "TrainParser"]

