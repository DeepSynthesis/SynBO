from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd

T = TypeVar("T")


def load_desc_from_file(
    desc_file: str | Path,
    idx_col: str = "SMILES",
    fillna: bool = False,
) -> pd.DataFrame:
    """Read one descriptor table and validate the index used to join reactions."""
    path = Path(desc_file)
    if not path.is_file():
        raise FileNotFoundError(f"Descriptor file does not exist: {path}")

    try:
        if path.suffix.lower() == ".csv":
            dataframe = pd.read_csv(path, index_col=idx_col)
        elif path.suffix.lower() in {".xlsx", ".xls"}:
            dataframe = pd.read_excel(path, index_col=idx_col)
        else:
            raise ValueError(f"Unsupported descriptor file format: {path.suffix}")
    except (OSError, ValueError, KeyError) as error:
        raise ValueError(f"Could not load descriptor file {path}. Check that index column '{idx_col}' exists.") from error

    if fillna:
        dataframe = dataframe.fillna(0.0)
    elif dataframe.isna().any().any():
        raise ValueError(f"Descriptor file '{path}' contains NaN values. Set fillna=True to replace them with zero.")

    if dataframe.index.has_duplicates:
        duplicates = dataframe.index[dataframe.index.duplicated()].unique().tolist()
        raise ValueError(f"Descriptor file '{path}' has duplicate index values: {duplicates}")

    dataframe.index = dataframe.index.astype(str)
    return dataframe


def _as_per_reagent(value: T | Sequence[T] | None, length: int, field_name: str) -> list[T | None]:
    """Broadcast one option to all reagent types or validate a per-reagent list."""
    if value is None:
        return [None] * length
    if isinstance(value, str):
        return [value] * length
    if len(value) != length:
        raise ValueError(f"{field_name} must be a string or contain {length} values")
    return list(value)


def load_desc_dict(
    reagent_types: Sequence[str],
    desc_dir: str | Path,
    name_suffix: Sequence[str | None] | str | None = None,
    index_col: Sequence[str | None] | str = "SMILES",
    return_condition_dict: bool = False,
    fillna: bool = False,
) -> dict[str, pd.DataFrame] | tuple[dict[str, pd.DataFrame], dict[str, list[str]]]:
    """Load one descriptor CSV per reagent type.

    A missing suffix means the conventional ``<reagent>_desc.csv`` name.
    """
    index_columns = _as_per_reagent(index_col, len(reagent_types), "index_col")
    name_suffixes = _as_per_reagent(name_suffix, len(reagent_types), "name_suffix")
    descriptor_directory = Path(desc_dir)
    desc_dict: dict[str, pd.DataFrame] = {}

    for reagent_type, index_column, suffix in zip(reagent_types, index_columns, name_suffixes):
        resolved_suffix = "_desc" if suffix is None else suffix
        desc_file = descriptor_directory / f"{reagent_type}{resolved_suffix}.csv"
        desc_dict[reagent_type] = load_desc_from_file(
            desc_file,
            idx_col=index_column or "SMILES",
            fillna=fillna,
        )

    if return_condition_dict:
        condition_dict = {name: table.index.tolist() for name, table in desc_dict.items()}
        return desc_dict, condition_dict
    return desc_dict


def load_condition_dict(
    reagent_types: Sequence[str],
    rxn_space_dir: str | Path,
    index_col: Sequence[str | None] | str | None = None,
    value_col: Sequence[str | None] | str | None = None,
) -> dict[str, list[str] | dict[str, Any]]:
    """Load selectable reaction conditions from one CSV per reagent type."""
    index_columns = _as_per_reagent(index_col, len(reagent_types), "index_col")
    value_columns = _as_per_reagent(value_col, len(reagent_types), "value_col")
    reaction_space_directory = Path(rxn_space_dir)
    condition_dict: dict[str, list[str] | dict[str, Any]] = {}

    for reagent_type, index_column, value_column in zip(reagent_types, index_columns, value_columns):
        csv_path = reaction_space_directory / f"{reagent_type}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Reaction-space file for '{reagent_type}' does not exist: {csv_path}")
        dataframe = pd.read_csv(csv_path)
        if "select" in dataframe.columns:
            dataframe = dataframe[dataframe["select"].astype(bool)]
        if index_column is not None:
            if index_column not in dataframe.columns:
                raise ValueError(f"Index column '{index_column}' not found in {csv_path}")
            dataframe = dataframe.set_index(index_column)
        if value_column is not None:
            if value_column not in dataframe.columns:
                raise ValueError(f"Value column '{value_column}' not found in {csv_path}")
            condition_dict[reagent_type] = dataframe[value_column].to_dict()
        else:
            condition_dict[reagent_type] = dataframe.index.astype(str).tolist()

    return condition_dict


def get_prev_rxn(file_root_dir: str | Path = ".", file_pattern: str = "batch-*.csv") -> pd.DataFrame:
    """Load matching batch files in deterministic filename order."""
    batch_files = sorted(Path(file_root_dir).glob(file_pattern))
    if not batch_files:
        raise FileNotFoundError(f"No files match '{file_pattern}' in {file_root_dir}")
    return pd.concat((pd.read_csv(file_path) for file_path in batch_files), ignore_index=True)
