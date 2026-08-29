"""PrepareDataCalculation: wrap ``mace_prepare_data`` as an AiiDA CalcJob."""

from __future__ import annotations

from typing import Any

import aiida.common.folders
from aiida.common import datastructures
from aiida.engine import CalcJobProcessSpec
from aiida.orm import Bool, Dict, Float, FolderData, Int, SinglefileData, Str

from aiida_mace.calculations.base import MaceCalcJob


class PrepareDataCalculation(MaceCalcJob):
    """CalcJob to convert XYZ datasets to sharded HDF5 and statistics.

    Wraps the upstream ``mace_prepare_data`` CLI. Outputs an ``h5/``
    directory containing HDF5 shards and ``h5/statistics.json``.
    """

    command_name = "mace_prepare_data"

    @classmethod
    def define(cls, spec: CalcJobProcessSpec) -> None:
        super().define(spec)

        spec.input("train_file", valid_type=SinglefileData, help="Training XYZ file.")
        spec.input(
            "valid_file",
            valid_type=SinglefileData,
            required=False,
            help="Validation XYZ file.",
        )
        spec.input(
            "test_file",
            valid_type=SinglefileData,
            required=False,
            help="Test XYZ file.",
        )
        spec.input("r_max", valid_type=Float, required=False, help="Cutoff radius.")
        spec.input(
            "num_process",
            valid_type=Int,
            required=False,
            help="Number of processes for parallel processing.",
        )
        spec.input(
            "valid_fraction",
            valid_type=Float,
            required=False,
            help="Fraction of data for validation.",
        )
        spec.input(
            "compute_statistics",
            valid_type=Bool,
            required=False,
            help="Whether to compute dataset statistics.",
        )
        spec.input(
            "batch_size",
            valid_type=Int,
            required=False,
            help="Batch size for processing.",
        )
        spec.input(
            "seed",
            valid_type=Int,
            required=False,
            help="Random seed.",
        )
        spec.input(
            "energy_key",
            valid_type=Str,
            required=False,
            help="Key for energy in XYZ file.",
        )
        spec.input(
            "forces_key",
            valid_type=Str,
            required=False,
            help="Key for forces in XYZ file.",
        )
        spec.input(
            "stress_key",
            valid_type=Str,
            required=False,
            help="Key for stress in XYZ file.",
        )
        spec.input(
            "virials_key",
            valid_type=Str,
            required=False,
            help="Key for virials in XYZ file.",
        )
        spec.input(
            "head_key",
            valid_type=Str,
            required=False,
            help="Key for head in XYZ file.",
        )
        spec.input(
            "heads",
            valid_type=Str,
            required=False,
            help="Heads specification.",
        )
        spec.input(
            "h5_prefix",
            valid_type=Str,
            required=False,
            help="Prefix for HDF5 output files.",
        )
        spec.input(
            "shuffle",
            valid_type=Bool,
            required=False,
            help="Whether to shuffle the data.",
        )
        spec.input(
            "config_type_weights",
            valid_type=Dict,
            required=False,
            help="Weights for different configuration types.",
        )

        spec.output(
            "statistics",
            valid_type=Dict,
            required=True,
            help="Dataset statistics computed by mace_prepare_data.",
        )

        spec.output(
            "hdf5_output",
            valid_type=FolderData,
            required=False,
            help="HDF5 shards in a folder.",
        )

        spec.exit_code(
            310,
            "ERROR_MISSING_STATISTICS",
            message="h5/statistics.json is missing from retrieved files.",
        )

        spec.inputs["metadata"]["options"]["parser_name"].default = (
            "mace.prepare_data_parser"
        )

    def prepare_for_submission(
        self, folder: aiida.common.folders.Folder
    ) -> datastructures.CalcInfo:
        """Stage inputs, build command, and return CalcInfo."""
        # Stage training file
        with self.inputs.train_file.open(mode="rb") as handle:
            folder.create_file_from_filelike(handle, "train.xyz")

        # Stage optional validation file
        if "valid_file" in self.inputs:
            with self.inputs.valid_file.open(mode="rb") as handle:
                folder.create_file_from_filelike(handle, "valid.xyz")

        # Stage optional test file
        if "test_file" in self.inputs:
            with self.inputs.test_file.open(mode="rb") as handle:
                folder.create_file_from_filelike(handle, "test.xyz")

        # Build typed parameters
        typed: dict[str, Any] = {
            "train_file": "train.xyz",
        }
        if "valid_file" in self.inputs:
            typed["valid_file"] = "valid.xyz"
        if "test_file" in self.inputs:
            typed["test_file"] = "test.xyz"
        for name in (
            "r_max",
            "num_process",
            "valid_fraction",
            "compute_statistics",
            "batch_size",
            "seed",
            "energy_key",
            "forces_key",
            "stress_key",
            "virials_key",
            "head_key",
            "heads",
            "h5_prefix",
            "shuffle",
        ):
            if name in self.inputs:
                typed[name] = self.inputs[name].value
        if "config_type_weights" in self.inputs:
            typed["config_type_weights"] = self.inputs.config_type_weights.get_dict()

        cmdline = self._build_command(typed)

        # Retrieve the h5/ directory containing HDF5 shards and statistics
        retrieve_list: list = [("h5/", "h5", 0)]

        return self._make_calcinfo(cmdline, retrieve_list)
