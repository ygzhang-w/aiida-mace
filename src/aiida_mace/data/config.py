"""MACE YAML/JSON config data type."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from aiida.orm import SinglefileData
import yaml


class MaceConfigData(SinglefileData):
    """Single-file MACE config with parsed dictionary access."""

    def __init__(self, file: str | Path | None = None, filename: str | None = None) -> None:
        super().__init__(file=file, filename=filename)
        if file is not None:
            self.base.attributes.set("source_filename", Path(file).name)

    @property
    def as_dict(self) -> dict[str, Any]:
        """Parse the config file as YAML or JSON."""
        text = self.get_content()
        source = self.base.attributes.get("source_filename", self.filename)
        if str(source).lower().endswith(".json"):
            parsed = json.loads(text)
        else:
            parsed = yaml.safe_load(text)
        if parsed is None:
            return {}
        if not isinstance(parsed, dict):
            raise ValueError("MACE config must parse to a mapping")
        return dict(parsed)

    @property
    def normalized_dict(self) -> dict[str, Any]:
        """Return a deep copy suitable for command generation."""
        return copy.deepcopy(self.as_dict)
