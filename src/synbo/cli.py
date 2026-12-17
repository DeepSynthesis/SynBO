import json
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import typer
from pydantic import ValidationError
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from .cli_config import CLIConfig
from .synbo import ReactionOptimizer
from .utils.export_data import resave_output_results
from .utils.load_data import load_desc_from_file

app = typer.Typer(
    name="synbo",
    help="Reaction optimization with Bayesian optimization",
    rich_markup_mode="rich",
)
console = Console()


def _package_version() -> str:
    from . import __version__

    return __version__


def version_callback(value: bool) -> None:
    if value:
        console.print(f"[bold blue]synbo[/bold blue] version [green]{_package_version()}[/green]")
        raise typer.Exit()


@app.callback()
def main(
    version_flag: Annotated[
        bool | None,
        typer.Option("--version", "-v", callback=version_callback, is_eager=True),
    ] = None,
) -> None:
    """Optimize a discrete reaction space from a validated JSON configuration."""


def _load_config(config_file: Path) -> CLIConfig:
    if not config_file.is_file():
        raise typer.BadParameter(f"Configuration file not found: {config_file}")
    try:
        with config_file.open(encoding="utf-8") as config_handle:
            raw_config = json.load(config_handle)
    except json.JSONDecodeError as error:
        raise typer.BadParameter(f"Invalid JSON in {config_file}: {error.msg}") from error
    try:
        return CLIConfig.model_validate(raw_config)
    except ValidationError as error:
        details = "; ".join(f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}" for item in error.errors())
        raise typer.BadParameter(f"Invalid SynBO configuration: {details}") from error


def _with_overrides(config: CLIConfig, **sections: dict[str, Any]) -> CLIConfig:
    data = config.model_dump(mode="json")
    for section, overrides in sections.items():
        data[section].update({key: value for key, value in overrides.items() if value is not None})
    try:
        return CLIConfig.model_validate(data)
    except ValidationError as error:
        details = "; ".join(f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}" for item in error.errors())
        raise typer.BadParameter(f"Invalid command-line override: {details}") from error


def _resolve_path(path: Path | None, config_file: Path) -> Path | None:
    if path is None:
        return None
    return path if path.is_absolute() else config_file.parent / path


def _descriptor_tables(config: CLIConfig, config_file: Path) -> dict[str, pd.DataFrame] | None:
    if config.descriptor_files is None:
        return None
    return {
        condition_type: load_desc_from_file(
            _resolve_path(descriptor.path, config_file),
            idx_col=descriptor.index_col,
            fillna=descriptor.fillna,
        )
        for condition_type, descriptor in config.descriptor_files.items()
    }


def _build_optimizer(config: CLIConfig, config_file: Path, opt_type: str) -> ReactionOptimizer:
    output_path = _resolve_path(config.output.path, config_file)
    save_dir = output_path.parent if output_path and output_path.suffix else output_path
    optimizer = ReactionOptimizer(
        opt_metrics=config.opt_metrics,
        opt_metric_settings=(
            None if config.opt_metric_settings is None else [setting.model_dump() for setting in config.opt_metric_settings]
        ),
        opt_type=opt_type,
        random_seed=config.random_seed,
        progress_level=config.progress_level,
        save_dir=save_dir or config_file.parent,
    )
    optimizer.load_rxn_space(config.condition_dict)
    optimizer.load_desc(_descriptor_tables(config, config_file))
    return optimizer


def _save_results(optimizer: ReactionOptimizer, config: CLIConfig, config_file: Path) -> Path:
    output = config.output
    return optimizer.save_results(
        filetype=output.filetype,
        figure_output=output.figure_output,
        figure_path=_resolve_path(output.figure_path, config_file),
        suffix=output.suffix,
        transpose=output.transpose,
        save_dir=_resolve_path(output.path, config_file),
    )


@app.command()
def init(
    config_file: Annotated[Path, typer.Argument(help="Complete SynBO JSON configuration")],
    batch_size: Annotated[
        int | None,
        typer.Option("--batch-size", "-b", min=1, help="Override initialization.batch_size"),
    ] = None,
    method: Annotated[
        str | None,
        typer.Option("--method", "-m", help="Override initialization.sampling_method"),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Override output.path (directory or filename)"),
    ] = None,
    filetype: Annotated[
        str | None,
        typer.Option("--filetype", help="Override output.filetype: csv, excel, xlsx, json"),
    ] = None,
) -> None:
    """Create an initial experimental batch."""
    config = _with_overrides(
        _load_config(config_file),
        initialization={"batch_size": batch_size, "sampling_method": method},
        output={"path": output, "filetype": filetype},
    )
    optimizer = _build_optimizer(config, config_file, opt_type="init")
    settings = config.initialization
    optimizer.initialize(
        batch_size=settings.batch_size,
        desc_normalize=settings.desc_normalize,
        sampling_method=settings.sampling_method,
        refine_desc=settings.refine_desc,
    )
    saved_path = _save_results(optimizer, config, config_file)
    console.print(f"[green]✓ Initialization completed successfully: {saved_path}[/green]")


@app.command()
def optimize(
    config_file: Annotated[Path, typer.Argument(help="Complete SynBO JSON configuration")],
    prev_data: Annotated[Path, typer.Argument(help="Previous reaction data (CSV)")],
    batch_size: Annotated[
        int | None,
        typer.Option("--batch-size", "-b", min=1, help="Override optimization.batch_size"),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option("--device", help="Override optimization.device"),
    ] = None,
    drop_invalid_rows: Annotated[
        bool | None,
        typer.Option(
            "--drop-invalid-rows/--keep-invalid-rows",
            help="Override optimization.drop_rxn",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Override output.path (directory or filename)"),
    ] = None,
    filetype: Annotated[
        str | None,
        typer.Option("--filetype", help="Override output.filetype: csv, excel, xlsx, json"),
    ] = None,
) -> None:
    """Recommend the next batch with Bayesian optimization."""
    if not prev_data.is_file():
        raise typer.BadParameter(f"Previous-data file not found: {prev_data}")
    config = _with_overrides(
        _load_config(config_file),
        optimization={
            "batch_size": batch_size,
            "device": device,
            "drop_rxn": drop_invalid_rows,
        },
        output={"path": output, "filetype": filetype},
    )
    optimizer = _build_optimizer(config, config_file, opt_type="opt")
    optimizer.load_prev_rxn(pd.read_csv(prev_data), drop_rxn=config.optimization.drop_rxn)
    settings = config.optimization
    optimizer.optimize(
        batch_size=settings.batch_size,
        desc_normalize=settings.desc_normalize,
        refine_desc=settings.refine_desc,
        optimize_method="BO",
        device=settings.device,
        **settings.bo.model_dump(),
    )
    saved_path = _save_results(optimizer, config, config_file)
    console.print(f"[green]✓ Optimization completed successfully: {saved_path}[/green]")


@app.command("hypervolume")
def hypervolume(
    config_file: Annotated[Path, typer.Argument(help="Complete SynBO JSON configuration")],
    prev_data: Annotated[Path, typer.Argument(help="Previous reaction data (CSV)")],
    batch_id: Annotated[int | None, typer.Option("--batch-id", help="Calculate only through this batch")] = None,
    by_batch: Annotated[bool, typer.Option("--by-batch", help="Report cumulative HV for every batch")] = False,
    reference_point_multiplier: Annotated[
        float,
        typer.Option("--reference-point-multiplier", min=0, help="Normalized HV reference-point multiplier"),
    ] = 1.0,
) -> None:
    """Calculate the public ``ReactionOptimizer`` hypervolume diagnostics."""
    if not prev_data.is_file():
        raise typer.BadParameter(f"Previous-data file not found: {prev_data}")
    config = _load_config(config_file)
    optimizer = _build_optimizer(config, config_file, opt_type="opt")
    optimizer.load_prev_rxn(pd.read_csv(prev_data), drop_rxn=config.optimization.drop_rxn)
    result = (
        optimizer.calculate_hv_by_batch(reference_point_multiplier=reference_point_multiplier)
        if by_batch
        else optimizer.calculate_current_hv(
            batch_id=batch_id,
            reference_point_multiplier=reference_point_multiplier,
        )
    )
    console.print_json(json.dumps(result.to_dict(orient="records") if by_batch else result, default=str))


@app.command("resave")
def resave(
    input_file: Annotated[Path, typer.Argument(help="Existing SynBO CSV, Excel, or JSON output")],
    output_file: Annotated[Path, typer.Argument(help="Target CSV, Excel, or JSON output")],
    condition_columns: Annotated[
        list[str],
        typer.Option("--condition-column", "-c", help="Condition column; repeat once for each condition type"),
    ],
    metric_columns: Annotated[
        list[str],
        typer.Option("--metric-column", "-m", help="Metric column; repeat once for each objective"),
    ],
    figure_output: Annotated[
        list[str] | None,
        typer.Option("--figure-output", help="Condition columns rendered as molecule images in Excel; repeat as needed"),
    ] = None,
    figure_path: Annotated[Path | None, typer.Option("--figure-path", help="Directory for generated molecule images")] = None,
    transpose: Annotated[bool, typer.Option("--transpose", help="Transpose exported Excel sheet")] = False,
) -> None:
    """Convert an existing result file."""
    result_path = resave_output_results(
        input_file=input_file,
        output_file=output_file,
        condition_columns=condition_columns,
        metrics_columns=metric_columns,
        figure_output=figure_output or [],
        figure_path=figure_path,
        transpose=transpose,
    )
    console.print(f"[green]✓ Results converted successfully: {result_path}[/green]")


@app.command()
def validate(config_file: Annotated[Path, typer.Argument(help="Complete SynBO JSON configuration")]) -> None:
    """Validate a configuration and its descriptor files without running BO."""
    try:
        config = _load_config(config_file)
        optimizer = _build_optimizer(config, config_file, opt_type="auto")
    except (typer.BadParameter, ValueError, TypeError, FileNotFoundError) as error:
        console.print(f"[red]Invalid configuration: {error}[/red]")
        raise typer.Exit(1) from error

    table = Table(title="SynBO Configuration Summary")
    table.add_column("Section", style="cyan")
    table.add_column("Value", style="yellow")
    table.add_row("Optimization metrics", ", ".join(optimizer.opt_metrics))
    table.add_row("Condition types", ", ".join(optimizer.condition_types))
    table.add_row("Descriptors", "Files" if config.descriptor_files else "One-hot generated")
    table.add_row(
        "Initialization",
        f"{config.initialization.sampling_method}, batch={config.initialization.batch_size}",
    )
    table.add_row(
        "Optimization",
        f"BO/{config.optimization.bo.sg_model}/{config.optimization.bo.acq_func}, " f"batch={config.optimization.batch_size}",
    )
    table.add_row("Output", f"{config.output.filetype}: {config.output.path or config_file.parent}")
    console.print(table)
    console.print("[green]✓ Configuration is valid.[/green]")


@app.command("schema")
def schema(
    output_file: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write JSON Schema to this file"),
    ] = None,
) -> None:
    """Print or save the machine-readable schema for a complete SynBO config."""
    schema_json = json.dumps(CLIConfig.model_json_schema(), indent=2)
    if output_file is None:
        console.print_json(schema_json)
    else:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(schema_json, encoding="utf-8")
        console.print(f"[green]✓ Configuration schema written to {output_file}[/green]")


@app.command("create-config")
def create_config(
    output_file: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output configuration file path"),
    ] = Path("synbo_config.json"),
) -> None:
    """Write a minimal configuration for a standard BO workflow."""
    sample_config = {
        "opt_metrics": ["yield"],
        "opt_metric_settings": [{"opt_direct": "max", "opt_range": [0, 100]}],
        "condition_dict": {
            "catalyst": ["Pd(PPh3)4", "Pd(OAc)2", "PdCl2"],
            "solvent": ["THF", "DMF", "toluene"],
        },
        "initialization": {"batch_size": 5, "sampling_method": "lhs"},
        "optimization": {
            "batch_size": 5,
            "device": "auto",
            "bo": {
                "sg_model": "HCGP",
                "acq_func": "EI",
                "accuracy": "medium",
            },
        },
        "output": {"path": "results", "filetype": "csv"},
    }
    CLIConfig.model_validate(sample_config)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(sample_config, indent=2), encoding="utf-8")
    console.print(
        Panel(
            f"[green]✓ Sample configuration created at {output_file}[/green]",
            title="Configuration Created",
        )
    )


if __name__ == "__main__":
    app()
