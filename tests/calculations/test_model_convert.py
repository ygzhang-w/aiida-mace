from __future__ import annotations

import pytest
from aiida.orm import Bool, Dict, Str

from aiida_mace.data.model import MaceModelData


def _inputs(code, tiny_model_file, operation: str, **kwargs):
    return {
        "code": code,
        "model": MaceModelData(file=tiny_model_file),
        "operation": Str(operation),
        "metadata": {
            "options": {
                "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            },
        },
        **kwargs,
    }


def test_device_conversion_dry_run(
    fixture_sandbox,
    generate_calc_job,
    phase_e_code_factory,
    tiny_model_file,
) -> None:
    code = phase_e_code_factory("mace_convert_device", "mace.model_convert")
    calc_info = generate_calc_job(
        fixture_sandbox,
        "mace.model_convert",
        _inputs(code, tiny_model_file, "device", target_device=Str("cpu")),
    )
    assert {"input.model", "extract_metadata.py"} <= set(
        fixture_sandbox.get_content_list()
    )
    assert calc_info.codes_info[0].cmdline_params == [
        "input.model",
        "--target_device",
        "cpu",
        "--output_file",
        "converted.model",
    ]
    assert "converted.model" in calc_info.retrieve_list
    assert "model_metadata.json" in calc_info.retrieve_list
    assert "python extract_metadata.py --model converted.model" in calc_info.append_text


def test_head_listing_has_no_model_retrieval(
    fixture_sandbox,
    generate_calc_job,
    phase_e_code_factory,
    tiny_model_file,
) -> None:
    code = phase_e_code_factory("mace_select_head", "mace.model_convert")
    calc_info = generate_calc_job(
        fixture_sandbox,
        "mace.model_convert",
        _inputs(code, tiny_model_file, "head", list_heads=Bool(True)),
    )
    assert calc_info.codes_info[0].cmdline_params == ["input.model", "--list_heads"]
    assert "converted.model" not in calc_info.retrieve_list
    assert "model_metadata.json" not in calc_info.retrieve_list
    assert not calc_info.append_text


@pytest.mark.parametrize("operation", ["e3nn_to_cueq", "cueq_to_e3nn"])
def test_backend_conversion_forces_file_output(
    fixture_sandbox,
    generate_calc_job,
    phase_e_code_factory,
    tiny_model_file,
    operation,
) -> None:
    executable = {
        "e3nn_to_cueq": "mace_e3nn_cueq",
        "cueq_to_e3nn": "mace_cueq_to_e3nn",
    }[operation]
    code = phase_e_code_factory(executable, "mace.model_convert")
    calc_info = generate_calc_job(
        fixture_sandbox,
        "mace.model_convert",
        _inputs(code, tiny_model_file, operation),
    )
    assert calc_info.codes_info[0].cmdline_params == [
        "input.model",
        "--output_model",
        "converted.model",
        "--device",
        "cpu",
        "--return_model",
    ]
    assert "input.converted.model" in calc_info.retrieve_list
    assert "python extract_metadata.py --model input.converted.model" in calc_info.append_text


def test_device_operation_requires_target_device(
    phase_e_code_factory,
    tiny_model_file,
) -> None:
    from aiida_mace.calculations.model_convert import validate_model_convert_inputs

    message = validate_model_convert_inputs(
        {
            "model": MaceModelData(file=tiny_model_file),
            "operation": Str("device"),
        }
    )
    assert message == "operation=device requires target_device"


def test_head_name_and_listing_are_mutually_exclusive(tiny_model_file) -> None:
    from aiida_mace.calculations.model_convert import validate_model_convert_inputs

    message = validate_model_convert_inputs(
        {
            "model": MaceModelData(file=tiny_model_file),
            "operation": Str("head"),
            "head_name": Str("Default"),
            "list_heads": Bool(True),
        }
    )
    assert "mutually exclusive" in message


def test_reserved_output_parameter_is_rejected(tiny_model_file) -> None:
    from aiida_mace.calculations.model_convert import validate_model_convert_inputs

    message = validate_model_convert_inputs(
        {
            "model": MaceModelData(file=tiny_model_file),
            "operation": Str("device"),
            "target_device": Str("cpu"),
            "parameters": Dict({"output_file": "escape.model"}),
        }
    )
    assert "reserved parameters" in message


def test_head_extraction_with_explicit_false_listing(
    fixture_sandbox,
    generate_calc_job,
    phase_e_code_factory,
    tiny_model_file,
) -> None:
    code = phase_e_code_factory("mace_select_head", "mace.model_convert")
    calc_info = generate_calc_job(
        fixture_sandbox,
        "mace.model_convert",
        _inputs(
            code,
            tiny_model_file,
            "head",
            head_name=Str("Default"),
            list_heads=Bool(False),
        ),
    )
    assert calc_info.codes_info[0].cmdline_params == [
        "input.model",
        "--head_name",
        "Default",
        "--output_file",
        "converted.model",
    ]


def test_invalid_operation_has_exact_validation_message(tiny_model_file) -> None:
    from aiida_mace.calculations.model_convert import validate_model_convert_inputs

    message = validate_model_convert_inputs(
        {
            "model": MaceModelData(file=tiny_model_file),
            "operation": Str("unknown"),
        }
    )
    assert message == "unsupported conversion operation: unknown"


def test_cross_operation_control_is_rejected(tiny_model_file) -> None:
    from aiida_mace.calculations.model_convert import validate_model_convert_inputs

    message = validate_model_convert_inputs(
        {
            "model": MaceModelData(file=tiny_model_file),
            "operation": Str("device"),
            "target_device": Str("cpu"),
            "head_name": Str("Default"),
        }
    )
    assert message == "inputs not valid for operation=device: head_name"


def test_unknown_long_tail_parameter_raises(
    fixture_sandbox,
    generate_calc_job,
    phase_e_code_factory,
    tiny_model_file,
) -> None:
    code = phase_e_code_factory("mace_convert_device", "mace.model_convert")
    with pytest.raises(ValueError, match="bogus"):
        generate_calc_job(
            fixture_sandbox,
            "mace.model_convert",
            _inputs(
                code,
                tiny_model_file,
                "device",
                target_device=Str("cpu"),
                parameters=Dict({"bogus": True}),
            ),
        )


def test_model_convert_rejects_invalid_resources_at_construction(
    fixture_sandbox,
    generate_calc_job,
    phase_e_code_factory,
    tiny_model_file,
) -> None:
    """Regression: composed validators pass through CalcJob's scheduler resource check."""
    code = phase_e_code_factory("mace_convert_device", "mace.model_convert")
    inputs = _inputs(
        code,
        tiny_model_file,
        "device",
        target_device=Str("cpu"),
    )
    # Overwrite resources with scheduler-invalid values (zero machines).
    inputs["metadata"]["options"]["resources"] = {"num_machines": 0, "num_mpiprocs_per_machine": 1}
    with pytest.raises(Exception, match="resources"):
        generate_calc_job(fixture_sandbox, "mace.model_convert", inputs)


def test_model_convert_rejects_code_computer_mismatch(
    fixture_sandbox,
    generate_calc_job,
    aiida_computer_local,
    phase_e_code_factory,
    tiny_model_file,
) -> None:
    """Regression: composed validators pass through CalcJob's computer consistency check."""
    code = phase_e_code_factory("mace_convert_device", "mace.model_convert")
    inputs = _inputs(
        code,
        tiny_model_file,
        "device",
        target_device=Str("cpu"),
    )
    # Inject a *different* computer in metadata to trigger the mismatch.
    other_computer = aiida_computer_local(label="mismatch-computer")
    inputs["metadata"]["computer"] = other_computer
    with pytest.raises(Exception, match="[Cc]omputer"):
        generate_calc_job(fixture_sandbox, "mace.model_convert", inputs)
