"""Foundation model registry for MACE pretrained models."""

from __future__ import annotations

from dataclasses import dataclass

from aiida_mace.enums import FoundationFamily, coerce_enum


@dataclass(frozen=True)
class FoundationModelSpec:
    family: FoundationFamily
    key: str
    url: str
    license: str
    requires_license_acceptance: bool
    description: str


def _spec(
    family: FoundationFamily,
    key: str,
    url: str,
    license_name: str,
    description: str,
) -> FoundationModelSpec:
    return FoundationModelSpec(
        family=family,
        key=key,
        url=url,
        license=license_name,
        requires_license_acceptance=license_name != "MIT",
        description=description,
    )


FOUNDATION_MODEL_SPECS: tuple[FoundationModelSpec, ...] = (
    # --- MACE-MP (MIT) ---
    _spec(FoundationFamily.MACE_MP, "small", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/2023-12-10-mace-128-L0_energy_epoch-249.model", "MIT", "MACE-MP small"),
    _spec(FoundationFamily.MACE_MP, "medium", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/2023-12-03-mace-128-L1_epoch-199.model", "MIT", "MACE-MP medium"),
    _spec(FoundationFamily.MACE_MP, "large", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/MACE_MPtrj_2022.9.model", "MIT", "MACE-MP large"),
    _spec(FoundationFamily.MACE_MP, "small-0b", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0b/mace_agnesi_small.model", "MIT", "MACE-MP 0b small"),
    _spec(FoundationFamily.MACE_MP, "medium-0b", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0b/mace_agnesi_medium.model", "MIT", "MACE-MP 0b medium"),
    _spec(FoundationFamily.MACE_MP, "small-0b2", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0b2/mace-small-density-agnesi-stress.model", "MIT", "MACE-MP 0b2 small"),
    _spec(FoundationFamily.MACE_MP, "medium-0b2", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0b2/mace-medium-density-agnesi-stress.model", "MIT", "MACE-MP 0b2 medium"),
    _spec(FoundationFamily.MACE_MP, "large-0b2", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0b2/mace-large-density-agnesi-stress.model", "MIT", "MACE-MP 0b2 large"),
    _spec(FoundationFamily.MACE_MP, "medium-0b3", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0b3/mace-mp-0b3-medium.model", "MIT", "MACE-MP 0b3 medium"),
    # --- MACE-MPA (MIT) ---
    _spec(FoundationFamily.MACE_MPA, "medium-mpa-0", "https://github.com/ACEsuit/mace-mp/releases/download/mace_mpa_0/mace-mpa-0-medium.model", "MIT", "MACE-MPA medium"),
    # --- MACE-OMAT (ASL) ---
    _spec(FoundationFamily.MACE_OMAT, "small-omat-0", "https://github.com/ACEsuit/mace-mp/releases/download/mace_omat_0/mace-omat-0-small.model", "ASL", "MACE-OMAT small"),
    _spec(FoundationFamily.MACE_OMAT, "medium-omat-0", "https://github.com/ACEsuit/mace-mp/releases/download/mace_omat_0/mace-omat-0-medium.model", "ASL", "MACE-OMAT medium"),
    # --- MACE-MATPES (ASL) ---
    _spec(FoundationFamily.MACE_MATPES, "mace-matpes-pbe-0", "https://github.com/ACEsuit/mace-foundations/releases/download/mace_matpes_0/MACE-matpes-pbe-omat-ft.model", "ASL", "MACE-MATPES PBE"),
    _spec(FoundationFamily.MACE_MATPES, "mace-matpes-r2scan-0", "https://github.com/ACEsuit/mace-foundations/releases/download/mace_matpes_0/MACE-matpes-r2scan-omat-ft.model", "ASL", "MACE-MATPES r2SCAN"),
    # --- MACE-MH (ASL) ---
    _spec(FoundationFamily.MACE_MH, "mh-0", "https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-0.model", "ASL", "MACE-MH v0"),
    _spec(FoundationFamily.MACE_MH, "mh-1", "https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-1.model", "ASL", "MACE-MH v1"),
    # --- MACE-OFF (ASL) ---
    _spec(FoundationFamily.MACE_OFF, "small", "https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off23/MACE-OFF23_small.model", "ASL", "MACE-OFF23 small"),
    _spec(FoundationFamily.MACE_OFF, "medium", "https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off23/MACE-OFF23_medium.model", "ASL", "MACE-OFF23 medium"),
    _spec(FoundationFamily.MACE_OFF, "large", "https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off23/MACE-OFF23_large.model", "ASL", "MACE-OFF23 large"),
    # --- MACE-Polar (review-required) ---
    _spec(FoundationFamily.MACE_POLAR, "polar-1-s", "https://github.com/ACEsuit/mace-foundations/releases/download/mace_polar_1/MACE-POLAR-1-S.model", "review-required", "MACE-Polar 1 small"),
    _spec(FoundationFamily.MACE_POLAR, "polar-1-m", "https://github.com/ACEsuit/mace-foundations/releases/download/mace_polar_1/MACE-POLAR-1-M.model", "review-required", "MACE-Polar 1 medium"),
    _spec(FoundationFamily.MACE_POLAR, "polar-1-l", "https://github.com/ACEsuit/mace-foundations/releases/download/mace_polar_1/MACE-POLAR-1-L.model", "review-required", "MACE-Polar 1 large"),
    # --- MACE-OMOL (ASL) ---
    _spec(FoundationFamily.MACE_OMOL, "extra_large", "https://github.com/ACEsuit/mace-foundations/releases/download/mace_omol_0/MACE-omol-0-extra-large-1024.model", "ASL", "MACE-OMOL extra-large"),
)

_SPEC_BY_KEY: dict[tuple[FoundationFamily, str], FoundationModelSpec] = {
    (spec.family, spec.key): spec for spec in FOUNDATION_MODEL_SPECS
}


def get_foundation_model_spec(
    family: str | FoundationFamily, key: str
) -> FoundationModelSpec:
    family_value = coerce_enum(FoundationFamily, family)
    try:
        return _SPEC_BY_KEY[(family_value, key)]
    except KeyError as exc:
        choices = ", ".join(
            sorted(spec.key for spec in FOUNDATION_MODEL_SPECS if spec.family is family_value)
        )
        raise KeyError(
            f"Unknown foundation model {family_value.value}/{key}. "
            f"Available keys: {choices}"
        ) from exc


def list_foundation_model_specs() -> tuple[FoundationModelSpec, ...]:
    return FOUNDATION_MODEL_SPECS


def requires_license_acceptance(spec: FoundationModelSpec) -> bool:
    return spec.requires_license_acceptance
