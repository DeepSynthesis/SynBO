from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import pandas as pd
from synbo.utils.logger import console
from synbo.utils.reporter import ReporterLike, coerce_reporter, emit_event
from datetime import datetime


def save_df(
    save_path: str | Path,
    filetype: Literal["csv", "excel", "xlsx", "json"] = "csv",
    selected_conditions: np.ndarray | None = None,
    condition_dict: Mapping[str, object] | None = None,
    recommend_type: Sequence[str] | None = None,
    batch_id: int = 0,
    pred_info: Mapping[str, Sequence[str]] | None = None,
    opt_metrics: Sequence[str] | None = None,
    figure_output: Sequence[str] | None = None,
    figure_path: str | Path | None = None,
    suffix: str | None = None,
    transpose: bool = False,
    reporter: ReporterLike = None,
) -> Path:
    """Save reaction optimization results to file.

    Args:
        save_path: Path to save results (directory or full file path)
        filetype: Output file format ('csv', 'excel', or 'json')
        selected_conditions: Array of selected condition combinations
        condition_types: List of condition type names
        recommend_type: List of recommendation types ('explore' or 'exploit')
        batch_id: Batch identifier
        pred_info: Dictionary with prediction data in format {"pred metric1": ["mean±std", ...], ...}
        opt_metrics: List of optimization metric names
        figure_output: List of figure types to generate
        figure_path: Path for figures
        suffix: Optional filename suffix
        transpose: Whether to transpose Excel output
        console_obj: Console object for logging (optional)
    """
    if selected_conditions is None or condition_dict is None or recommend_type is None or opt_metrics is None:
        raise ValueError("selected_conditions, condition_dict, recommend_type, and opt_metrics are required")
    reporter = coerce_reporter(reporter)
    figure_output = list(figure_output or [])
    save_path = Path(save_path)

    file_name = f"batch-{batch_id}_{datetime.now().strftime('%Y%m%d')}"
    if suffix:
        file_name = f"{file_name}_{suffix}"

    if save_path.is_dir() or not save_path.suffix:
        full_save_path = save_path / file_name
    else:
        full_save_path = save_path

    if not full_save_path.parent.exists():

        console.print(f"Creating directory: {full_save_path.parent}", style="yellow")
        emit_event(
            reporter,
            "message",
            "export",
            f"Creating directory: {full_save_path.parent}",
            level="warning",
            payload={"directory": str(full_save_path.parent)},
        )
        full_save_path.parent.mkdir(parents=True, exist_ok=True)

    selected_conditions = np.atleast_2d(selected_conditions)
    if selected_conditions.shape[1] != len(condition_dict):
        raise ValueError("selected_conditions column count must match condition_dict")
    if len(recommend_type) != len(selected_conditions):
        raise ValueError("recommend_type must contain one value per selected condition")

    pred_data = {}
    if pred_info is not None:
        pred_data = dict(pred_info)
    else:
        for metric in opt_metrics:
            pred_data[f"pred {metric}"] = ["-"] * len(selected_conditions)

    output_df = pd.DataFrame(
        {
            "batch": [batch_id] * len(selected_conditions),
            "index": range(1, len(selected_conditions) + 1),
            "type": recommend_type,
            **pd.DataFrame(selected_conditions, columns=condition_dict.keys()).to_dict("list"),
            **pred_data,
            **{metric: "[exp_data]" for metric in opt_metrics},
        }
    )

    if filetype == "csv":
        output_path = full_save_path.with_suffix(".csv")
        output_df.to_csv(output_path, index=False)
    elif filetype in {"excel", "xlsx"}:
        from synbo.utils.write_excel import ExcelWriter

        writer = ExcelWriter(condition_dict=condition_dict, opt_metrics=opt_metrics)
        writer.write_to_excel(
            output_df=output_df,
            batch_id=batch_id,
            figure_output=figure_output,
            figure_path=figure_path,
            save_path=full_save_path,
            transpose=transpose,
        )
        output_path = full_save_path.with_suffix(".xlsx")
    elif filetype == "json":
        output_path = full_save_path.with_suffix(".json")
        output_df.to_json(output_path, index=False, orient="records")
    else:
        raise ValueError(f"Unknown filetype: {filetype}")

    console.print(f"✓ Saved recommendations to: [cyan]{output_path}[/cyan]", style="green")
    emit_event(
        reporter,
        "message",
        "export",
        f"Saved recommendations to: {output_path}",
        level="success",
        payload={"path": str(output_path), "filetype": filetype},
    )
    return output_path


def resave_output_results(
    input_file: str | Path,
    output_file: str | Path,
    condition_columns: Sequence[str],
    metrics_columns: Sequence[str],
    condition_dict: Mapping[str, object] | None = None,
    figure_output: Sequence[str] | None = None,
    figure_path: str | Path | None = None,
    transpose: bool = False,
) -> Path:
    """Resave output results from one format to another.

    Args:
        input_file: Path to the input file
        output_file: Path to the output file
        condition_columns: List of column names that represent conditions
        metrics_columns: List of column names that represent metrics
        figure_output: List of figure types to generate (optional)
        figure_path: Path for figures (optional)
    """
    input_file = Path(input_file)
    output_file = Path(output_file)

    if not input_file.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_file}")

    condition_dict = condition_dict if condition_dict is not None else {k: None for k in condition_columns}

    input_suffix = input_file.suffix.lower()
    if input_suffix == ".csv":
        df = pd.read_csv(input_file)
    elif input_suffix in [".xlsx", ".xls"]:
        df = pd.read_excel(input_file)
    elif input_suffix == ".json":
        df = pd.read_json(input_file)
    else:
        raise ValueError(f"Unsupported input file format: {input_suffix}")

    output_suffix = output_file.suffix.lower()
    if output_suffix == ".csv":
        filetype = "csv"
    elif output_suffix in [".xlsx", ".xls"]:
        filetype = "excel"
    elif output_suffix == ".json":
        filetype = "json"
    else:
        raise ValueError(f"Unsupported output file format: {output_suffix}")

    opt_metrics = metrics_columns

    batch_id = df["batch"].iloc[0] if "batch" in df.columns else 0
    recommend_type = df["type"].tolist() if "type" in df.columns else ["explore"] * len(df)

    selected_conditions = df[condition_columns].values

    pred_info = None

    pred_columns = [col for col in df.columns if col.startswith("pred ")]

    if pred_columns:
        pred_info = {}
        for col in pred_columns:
            metric_name = col.replace("pred ", "")
            if metric_name in opt_metrics:
                pred_info[col] = df[col].fillna("-").astype(str).tolist()

    return save_df(
        save_path=output_file,
        filetype=filetype,
        selected_conditions=selected_conditions,
        condition_dict=condition_dict,
        recommend_type=recommend_type,
        batch_id=batch_id,
        pred_info=pred_info,
        opt_metrics=opt_metrics,
        figure_output=figure_output,
        figure_path=figure_path,
        transpose=transpose,
    )
