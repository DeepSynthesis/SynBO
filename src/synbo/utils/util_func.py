from functools import wraps
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ParamSpec, TypeVar
import numpy as np
import pandas as pd
from pathlib import Path
from indigo import Indigo
from indigo.renderer import IndigoRenderer
from rdkit import Chem
import re

LOGGER = logging.getLogger(__name__)
P = ParamSpec("P")
R = TypeVar("R")


def track_called(func: Callable[P, R]) -> Callable[P, R]:
    """Set ``_<method>_called`` after a decorated method succeeds."""

    @wraps(func)
    def wrapper(self: Any, *args: P.args, **kwargs: P.kwargs) -> R:
        setattr(self, f"_{func.__name__}_called", True)
        return func(self, *args, **kwargs)

    return wrapper


def check_smiles(smiles: str | Sequence[str]) -> tuple[bool, list[str]]:
    """Return whether every supplied SMILES value can be parsed by RDKit.

    Both the original comma-separated string input and the newer sequence input
    are supported. Whitespace around each value is ignored.
    """

    values = smiles.split(",") if isinstance(smiles, str) else smiles
    normalized_values = [value.strip() for value in values]
    invalid_smiles = [
        value
        for value in normalized_values
        if not value or Chem.MolFromSmiles(value) is None
    ]
    return not invalid_smiles, invalid_smiles


def generate_onehot_desc(condition_dict: Mapping[str, Sequence[Any]]) -> dict[str, pd.DataFrame]:
    """Create a descriptor table whose index exactly matches each condition list."""
    desc_dict: dict[str, pd.DataFrame] = {}
    for condition_type, values in condition_dict.items():
        condition_names = [str(value) for value in values]
        if len(condition_names) != len(set(condition_names)):
            raise ValueError(f"Condition type '{condition_type}' contains duplicate values")
        desc_dict[condition_type] = pd.DataFrame(
            np.eye(len(condition_names), dtype=float),
            index=condition_names,
        )
    return desc_dict


def check_desc_completeness(
    desc_dict: Mapping[str, pd.DataFrame],
    condition_dict: Mapping[str, Sequence[Any]],
) -> None:
    """Ensure every selectable condition has a matching descriptor row."""
    missing_tables = set(condition_dict) - set(desc_dict)
    if missing_tables:
        raise ValueError(f"Descriptor tables are missing condition types: {sorted(missing_tables)}")
    for condition_type, values in condition_dict.items():
        missing_values = set(map(str, values)) - set(desc_dict[condition_type].index.astype(str))
        if missing_values:
            raise ValueError(f"Missing values in {condition_type} description: {sorted(missing_values)}")


def get_opt_type(opt: str) -> str:
    """Return a presentation label for a known execution mode."""
    labels = {"opt": "Optimization", "init": "Initialization"}
    try:
        return labels[opt]
    except KeyError as error:
        raise ValueError(f"Unknown optimization type: {opt}") from error


def sanitize_filename(filename: str) -> str:
    illegal_chars = r'[<>:"/\\|?*]'
    safe_name = re.sub(illegal_chars, "_", filename)
    if len(safe_name) > 200:
        safe_name = safe_name[:200] + "_truncated"
    return safe_name


def plot_smiles(
    smiles: str,
    save_dir: str | Path,
    file_name: str | None = None,
    output_format: str = "png",
) -> dict[str, str | bool]:
    """
    Plot SMILES molecule as PNG or SVG

    Args:
        SMILES: SMILES string to plot
        save_dir: Directory to save the image
        file_name: Name of the file (default: SMILES string)
        output_format: Output format ("png" or "svg", default: "png")

    Returns:
        Dictionary with success status and file path if successful
    """
    parsed_molecule = Chem.MolFromSmiles(smiles)
    if parsed_molecule is None:
        return {"success": False}
    canonical_smiles = Chem.MolToSmiles(parsed_molecule, kekuleSmiles=True).replace("->", "").replace("<-", "")
    mol = Chem.MolFromSmiles(canonical_smiles)
    file_name = canonical_smiles if file_name is None else file_name
    if mol is None:
        return {"success": False}
    save_path_obj = Path(save_dir)
    if not save_path_obj.exists():
        save_path_obj.mkdir(parents=True, exist_ok=True)

    try:
        indigo = Indigo()
        renderer = IndigoRenderer(indigo)
        safe_name = sanitize_filename(file_name)

        if output_format.lower() == "svg":
            file_path = save_path_obj / f"{safe_name}.svg"
            indigo.setOption("render-output-format", "svg")
        else:
            file_path = save_path_obj / f"{safe_name}.png"
            indigo.setOption("render-output-format", "png")

        mol = indigo.loadMolecule(canonical_smiles)
        mol.layout()
        indigo.setOption("render-coloring", True)
        renderer.renderToFile(mol, str(file_path))

        return {"success": True, "file_path": str(file_path)}
    except Exception:
        LOGGER.exception("Could not render SMILES image")
        return {"success": False}
