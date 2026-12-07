"""Discovery and loading of compiled Symmetrix architecture variants."""

import importlib
import json
import os
import re
from importlib.resources import files


_VALID_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _package_files():
    return files(__package__)


def architecture_descriptors():
    """Return installed architecture descriptors keyed by architecture name."""
    descriptors = {}
    for path in _package_files().iterdir():
        if not path.name.startswith("_symmetrix_") or not path.name.endswith(".json"):
            continue
        try:
            descriptor = json.loads(path.read_text())
            name = descriptor["architecture"]
            module = descriptor["module"]
        except (OSError, KeyError, TypeError, json.JSONDecodeError):
            continue
        if _VALID_NAME.fullmatch(name) and module == f"_symmetrix_{name}":
            descriptors[name] = descriptor
    return descriptors


def available_architectures():
    """Return the names of the compiled variants in this installation."""
    return tuple(sorted(architecture_descriptors()))


def default_architecture():
    """Return the environment or wheel-selected default architecture."""
    environment_default = os.environ.get("SYMMETRIX_ARCHITECTURE")
    if environment_default:
        return environment_default

    try:
        manifest = json.loads((_package_files() / "architectures.json").read_text())
        manifest_default = manifest.get("default")
        if manifest_default:
            return manifest_default
    except (OSError, TypeError, json.JSONDecodeError):
        pass

    available = available_architectures()
    if "cpu" in available:
        return "cpu"
    if len(available) == 1:
        return available[0]
    raise RuntimeError(
        "No default Symmetrix architecture is configured; select one of "
        f"{available!r} explicitly."
    )


def load_native(architecture=None):
    """Load and return one compiled architecture variant."""
    architecture = architecture or default_architecture()
    if not isinstance(architecture, str) or not _VALID_NAME.fullmatch(architecture):
        raise ValueError(
            f"Invalid Symmetrix architecture name {architecture!r}; architecture "
            "names must be valid Python identifiers."
        )

    available = architecture_descriptors()
    if architecture not in available:
        raise RuntimeError(
            f"Symmetrix architecture {architecture!r} is not installed; available "
            f"architectures are {tuple(sorted(available))!r}."
        )

    module_name = available[architecture]["module"]
    try:
        return importlib.import_module(f".{module_name}", __package__)
    except ImportError as exc:
        raise RuntimeError(
            f"Cannot import Symmetrix architecture {architecture!r}; one of its "
            "runtime libraries may be unavailable."
        ) from exc
