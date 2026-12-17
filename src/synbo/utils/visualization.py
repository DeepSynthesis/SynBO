from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt


DEFAULT_FIGSIZE = (6.5, 4.5)
LINE_COLORS = ["#7153a1", "#4f75a3", "#b45475", "#d3991c"]
FILL_COLORS = ["#dfd3ed", "#cbe0f5", "#f5cbd2", "#eec978"]
UMAP_ALL_COLOR = "#b7d6f0"
UMAP_START_COLOR = "#30306f"
UMAP_EXPLORE_COLOR = "#0788cf"


def plot_optimization_history(
    data: pd.DataFrame | str | Path | Mapping[str, Sequence[pd.DataFrame] | pd.DataFrame],
    metric_columns: Sequence[str] | None = None,
    directions: Sequence[str] | Mapping[str, str] | None = None,
    batch_col: str = "batch",
    cumulative: bool = True,
    show_batch_distribution: bool = True,
    save_path: str | Path | None = None,
    figsize: tuple[float, float] | None = None,
):
    """Plot one batch-level optimization history figure for each metric.

    The plotting logic follows ``benchmark/utils/plots_batch.py``: for every
    metric, the boxplot shows the raw result distribution in the current batch,
    while the line shows the cumulative best value up to that batch.

    Args:
        data: Optimization history as a DataFrame/CSV/Excel path, or a mapping
            like ``{"SynBO": [run_1_df, run_2_df]}``.
        metric_columns: Objective columns to draw. If omitted, numeric columns
            except common metadata/prediction columns are used.
        directions: Objective directions, either a list aligned with
            ``metric_columns`` or a ``{metric: "max" | "min"}`` mapping.
            Defaults to ``"max"`` for every metric.
        batch_col: Column containing batch ids.
        cumulative: Whether to draw cumulative best values across batches.
        show_batch_distribution: Draw a boxplot of current batch values behind
            the cumulative best curve, matching the benchmark plotting style.
        save_path: Optional output path. If a directory or multiple metrics are
            provided, one file is saved per metric.
        figsize: Optional figure size for each separate figure.

    Returns:
        A ``{metric: (fig, ax)}`` dictionary.
    """

    history_runs = _coerce_history_runs(data)
    first_df = history_runs[0][2]
    _require_columns(first_df, [batch_col])
    metric_columns = _resolve_metric_columns(first_df, metric_columns, batch_col)
    direction_map = _resolve_directions(metric_columns, directions)

    best_records = []
    actual_records = []
    for model_name, run_idx, df in history_runs:
        _require_columns(df, [batch_col, *metric_columns])
        df = df.sort_values(batch_col).copy()

        for metric in metric_columns:
            direction = direction_map[metric]
            reducer = "max" if direction == "max" else "min"
            batch_best = (
                df[[batch_col, metric]]
                .dropna(subset=[metric])
                .groupby(batch_col, sort=True)[metric]
                .agg(reducer)
                .sort_index()
            )

            cumulative_best = batch_best
            if cumulative:
                cumulative_best = (
                    batch_best.cummax() if direction == "max" else batch_best.cummin()
                )

            for batch_idx, best_value in cumulative_best.items():
                best_records.append(
                    {
                        "batch": batch_idx,
                        "target": metric,
                        "value": best_value,
                        "model": model_name,
                        "run_idx": run_idx,
                    }
                )
            raw_values = df[[batch_col, metric]].dropna(subset=[metric])
            for _, row in raw_values.iterrows():
                actual_records.append(
                    {
                        "batch": row[batch_col],
                        "target": metric,
                        "value": row[metric],
                        "model": model_name,
                        "run_idx": run_idx,
                    }
                )

    best_df = pd.DataFrame(best_records)
    actual_df = pd.DataFrame(actual_records)
    for metric in metric_columns:
        if best_df[best_df["target"] == metric].empty:
            raise ValueError(f"No valid values found for metric '{metric}'.")

    model_names = list(dict.fromkeys(best_df["model"]))
    line_palette = _palette_for(model_names, LINE_COLORS)
    fill_palette = _palette_for(model_names, FILL_COLORS)
    if figsize is None:
        figsize = (7, 5)

    figures = {}
    save_paths = _resolve_separate_save_paths(
        save_path,
        metric_columns,
        default_prefix="optimization_history",
    )
    for metric in metric_columns:
        fig, ax = plt.subplots(figsize=figsize)
        metric_best = best_df[best_df["target"] == metric]
        metric_actual = actual_df[actual_df["target"] == metric]

        if show_batch_distribution:
            sns.boxplot(
                data=metric_actual,
                x="batch",
                y="value",
                hue="model",
                palette=fill_palette,
                ax=ax,
                width=0.6,
                fliersize=0,
                linewidth=1.0,
                zorder=5,
            )

        sns.lineplot(
            data=metric_best,
            x="batch",
            y="value",
            hue="model",
            palette=line_palette,
            errorbar=("ci", 95) if len(history_runs) > 1 else None,
            marker="o",
            markersize=6,
            linewidth=2.5,
            ax=ax,
            zorder=10,
        )
        ax.set_xlabel("Batch")
        ax.set_ylabel(f"Best {metric}")
        ax.tick_params(axis="both", which="major")
        ax.tick_params(axis="both", which="minor", width=1, length=4)
        ax.grid(True, linestyle="--", alpha=0.6, linewidth=0.8)
        for spine in ax.spines.values():
            spine.set_linewidth(1.2)
        _deduplicate_legend(ax)
        fig.tight_layout()
        _save_figure(fig, save_paths.get(metric))
        figures[metric] = (fig, ax)

    return figures


def plot_hypervolume_history(
    data: pd.DataFrame | str | Path | Mapping[str, Sequence[pd.DataFrame] | pd.DataFrame],
    metric_columns: Sequence[str],
    opt_metric_settings: Sequence[Mapping[str, object]],
    batch_col: str = "batch",
    value_col: str = "hv_normalized",
    reference_point_multiplier: float = 1.1,
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (7, 5),
):
    """Plot cumulative hypervolume history as a separate line figure.

    ``opt_metric_settings`` is required because HV must be normalized against a
    fixed theoretical range, not the sampled history range. Each item must
    include ``opt_direct`` and ``opt_range``.
    """

    from synbo.utils.hv_calculator import calculate_hypervolume_by_batch

    history_runs = _coerce_history_runs(data)
    for _, _, df in history_runs:
        _require_columns(df, [batch_col, *metric_columns])

    settings = _resolve_hv_metric_settings(
        metric_columns,
        opt_metric_settings,
    )
    records = []
    for model_name, run_idx, df in history_runs:
        hv_input = df.rename(columns={batch_col: "batch"}) if batch_col != "batch" else df
        hv_by_batch = calculate_hypervolume_by_batch(
            prev_rxn_info=hv_input,
            opt_metrics=list(metric_columns),
            opt_metric_settings=[dict(item) for item in settings],
            reference_point_multiplier=reference_point_multiplier,
            cummax=True,
        )
        if value_col not in hv_by_batch.columns:
            raise ValueError(f"Unknown HV value column '{value_col}'.")
        for _, row in hv_by_batch.iterrows():
            records.append(
                {
                    "batch": row["batch"],
                    "value": row[value_col],
                    "model": model_name,
                    "run_idx": run_idx,
                }
            )

    hv_df = pd.DataFrame(records)
    model_names = list(dict.fromkeys(hv_df["model"]))
    line_palette = _palette_for(model_names, LINE_COLORS)

    fig, ax = plt.subplots(figsize=figsize)
    sns.lineplot(
        data=hv_df,
        x="batch",
        y="value",
        hue="model",
        palette=line_palette,
        errorbar=("ci", 95) if len(history_runs) > 1 else None,
        marker="o",
        markersize=6,
        linewidth=2.5,
        ax=ax,
        zorder=10,
    )
    ax.set_xlabel("Batch")
    ax.set_ylabel("Hypervolume" if value_col == "hv" else "Normalized Hypervolume")
    ax.tick_params(axis="both", which="major")
    ax.tick_params(axis="both", which="minor", width=1, length=4)
    ax.grid(True, linestyle="--", alpha=0.6, linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    _deduplicate_legend(ax)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig, ax, hv_df


def plot_pareto_frontier(
    data: pd.DataFrame | str | Path,
    metric_columns: Sequence[str],
    directions: Sequence[str] | Mapping[str, str] | None = None,
    full_space: pd.DataFrame | str | Path | None = None,
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = DEFAULT_FIGSIZE,
):
    """Plot the Pareto frontier for two or more objective metrics.

    Pareto membership is computed with all metrics in ``metric_columns``. For
    more than two objectives, the plot shows the first two objectives while the
    highlighted frontier still comes from the full objective set.

    Returns:
        ``(fig, ax, pareto_df)`` where ``pareto_df`` contains the non-dominated
        rows from ``data``.
    """

    df = _load_dataframe(data)
    _require_columns(df, metric_columns)
    if len(metric_columns) < 2:
        raise ValueError("At least two metric columns are required for Pareto plotting.")

    direction_map = _resolve_directions(metric_columns, directions)
    pareto_mask = pareto_frontier_mask(df[metric_columns], direction_map)
    pareto_df = df.loc[pareto_mask].copy()

    x_col, y_col = metric_columns[:2]
    fig, ax = plt.subplots(figsize=figsize)

    if full_space is not None:
        full_df = _load_dataframe(full_space)
        _require_columns(full_df, metric_columns)
        full_mask = pareto_frontier_mask(full_df[metric_columns], direction_map)
        ax.scatter(
            full_df[x_col],
            full_df[y_col],
            s=26,
            color="#b8c1cc",
            alpha=0.35,
            label="Full space",
            zorder=1,
        )
        _draw_frontier_line(
            ax,
            full_df.loc[full_mask],
            x_col,
            y_col,
            direction_map[x_col],
            color="#5c6670",
            label="Full-space Pareto",
            zorder=2,
        )

    ax.scatter(
        df[x_col],
        df[y_col],
        s=42,
        color="#7aa6c2",
        alpha=0.65,
        label="Observed",
        zorder=3,
    )
    ax.scatter(
        pareto_df[x_col],
        pareto_df[y_col],
        s=75,
        color="#d35d6e",
        edgecolor="white",
        linewidth=0.8,
        label="Pareto frontier",
        zorder=4,
    )
    _draw_frontier_line(
        ax,
        pareto_df,
        x_col,
        y_col,
        direction_map[x_col],
        color="#d35d6e",
        label=None,
        zorder=5,
    )

    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.45)
    ax.legend(frameon=False)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig, ax, pareto_df


def umap_visualization(
    full_space: pd.DataFrame | str | Path,
    completed_data: pd.DataFrame | str | Path | None = None,
    starting_data: pd.DataFrame | str | Path | None = None,
    feature_columns: Sequence[str] | None = None,
    completed_indices: Iterable[int] | None = None,
    starting_indices: Iterable[int] | None = None,
    id_col: str | None = "index",
    method: str = "umap",
    fallback_to_pca: bool = True,
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (8, 8),
    random_state: int = 0,
):
    """Reduce the whole reaction space to 2D and highlight completed points.

    ``completed_data`` is drawn as the explored conditions. ``starting_data``
    is drawn separately in dark blue, matching the common SynBO UMAP figure.
    ``method`` accepts ``"umap"``, ``"pca"``, or ``"tsne"``. If UMAP is not
    installed and ``fallback_to_pca`` is true, PCA is used automatically.

    Returns:
        ``(fig, ax, embedding_df)``. ``embedding_df`` has columns ``UMAP1``,
        ``UMAP2``, ``starting`` and ``completed``.
    """

    full_df = _load_dataframe(full_space)
    features = _resolve_feature_columns(full_df, feature_columns)
    matrix = _build_feature_matrix(full_df, features)
    embedding = _reduce_to_2d(
        matrix,
        method=method,
        random_state=random_state,
        fallback_to_pca=fallback_to_pca,
    )
    completed_mask = _completed_mask(full_df, completed_data, completed_indices, id_col)
    starting_mask = _completed_mask(full_df, starting_data, starting_indices, id_col)

    embedding_df = pd.DataFrame(
        {
            "UMAP1": embedding[:, 0],
            "UMAP2": embedding[:, 1],
            "starting": starting_mask,
            "completed": completed_mask,
        },
        index=full_df.index,
    )

    fig, ax = plt.subplots(figsize=figsize)
    starting = embedding_df[embedding_df["starting"]]
    completed = embedding_df[embedding_df["completed"]]

    ax.scatter(
        embedding_df["UMAP1"],
        embedding_df["UMAP2"],
        s=95,
        color=UMAP_ALL_COLOR,
        alpha=0.78,
        label="All conditions",
        zorder=1,
    )
    if not starting.empty:
        ax.scatter(
            starting["UMAP1"],
            starting["UMAP2"],
            s=145,
            color=UMAP_START_COLOR,
            edgecolor="white",
            linewidth=1.6,
            label="Starting conditions",
            zorder=3,
        )
    ax.scatter(
        completed["UMAP1"],
        completed["UMAP2"],
        s=145,
        color=UMAP_EXPLORE_COLOR,
        edgecolor="white",
        linewidth=1.6,
        label="Explore conditions",
        zorder=4,
    )
    ax.set_title("UMAP Result with Selected Points", fontsize=24, pad=12)
    ax.set_xlabel("UMAP1", fontsize=19)
    ax.set_ylabel("UMAP2", fontsize=19)
    ax.tick_params(axis="both", labelsize=17, width=1.6, length=7)
    ax.legend(loc="lower right", frameon=True, fontsize=17)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    fig.tight_layout()
    _save_figure(fig, save_path)
    return fig, ax, embedding_df


def pareto_frontier_mask(
    values: pd.DataFrame | np.ndarray,
    directions: Sequence[str] | Mapping[str, str] | None = None,
) -> np.ndarray:
    """Return a boolean mask for non-dominated rows."""

    if isinstance(values, pd.DataFrame):
        columns = list(values.columns)
        direction_map = _resolve_directions(columns, directions)
        arr = values.to_numpy(dtype=float)
        direction_list = [direction_map[col] for col in columns]
    else:
        arr = np.asarray(values, dtype=float)
        direction_list = list(directions or ["max"] * arr.shape[1])

    if arr.ndim != 2:
        raise ValueError("values must be a 2D array or DataFrame.")
    if len(direction_list) != arr.shape[1]:
        raise ValueError("directions length must match number of metrics.")

    transformed = arr.copy()
    for i, direction in enumerate(direction_list):
        if direction == "max":
            transformed[:, i] *= -1
        elif direction != "min":
            raise ValueError(f"Unknown direction '{direction}'. Use 'max' or 'min'.")

    n_points = transformed.shape[0]
    is_pareto = np.ones(n_points, dtype=bool)
    for i in range(n_points):
        if not is_pareto[i]:
            continue
        dominates_i = np.all(transformed <= transformed[i], axis=1) & np.any(
            transformed < transformed[i], axis=1
        )
        if np.any(dominates_i):
            is_pareto[i] = False
    return is_pareto


def _load_dataframe(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()

    path = Path(data)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def _coerce_history_runs(
    data: pd.DataFrame | str | Path | Mapping[str, Sequence[pd.DataFrame] | pd.DataFrame],
) -> list[tuple[str, int, pd.DataFrame]]:
    if isinstance(data, Mapping):
        runs = []
        for model_name, model_data in data.items():
            if isinstance(model_data, (pd.DataFrame, str, Path)):
                model_runs = [model_data]
            else:
                model_runs = list(model_data)
            for run_idx, run_data in enumerate(model_runs):
                runs.append((str(model_name), run_idx, _load_dataframe(run_data)))
        if not runs:
            raise ValueError("No optimization history data was provided.")
        return runs

    return [("SynBO", 0, _load_dataframe(data))]


def _require_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _resolve_metric_columns(
    df: pd.DataFrame,
    metric_columns: Sequence[str] | None,
    batch_col: str,
) -> list[str]:
    if metric_columns is not None:
        metric_columns = list(metric_columns)
        _require_columns(df, metric_columns)
        return metric_columns

    excluded = {
        batch_col,
        "batch_index",
        "round_index",
        "index",
    }
    metrics = [
        col
        for col in df.select_dtypes(include=[np.number]).columns
        if col not in excluded and not col.startswith("pred ")
    ]
    if not metrics:
        raise ValueError("No numeric metric columns found. Please pass metric_columns.")
    return metrics


def _resolve_feature_columns(
    df: pd.DataFrame,
    feature_columns: Sequence[str] | None,
) -> list[str]:
    if feature_columns is not None:
        feature_columns = list(feature_columns)
        _require_columns(df, feature_columns)
        return feature_columns

    excluded = {"batch", "batch_index", "round_index", "index", "type"}
    return [col for col in df.columns if col not in excluded and not col.startswith("pred ")]


def _resolve_directions(
    metric_columns: Sequence[str],
    directions: Sequence[str] | Mapping[str, str] | None,
) -> dict[str, str]:
    if directions is None:
        return {metric: "max" for metric in metric_columns}
    if isinstance(directions, Mapping):
        direction_map = {metric: directions.get(metric, "max") for metric in metric_columns}
    else:
        if len(directions) != len(metric_columns):
            raise ValueError("directions length must match metric_columns length.")
        direction_map = dict(zip(metric_columns, directions))

    invalid = {metric: value for metric, value in direction_map.items() if value not in {"max", "min"}}
    if invalid:
        raise ValueError(f"Invalid optimization directions: {invalid}")
    return direction_map


def _resolve_hv_metric_settings(
    metric_columns: Sequence[str],
    opt_metric_settings: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    if len(opt_metric_settings) != len(metric_columns):
        raise ValueError("opt_metric_settings length must match metric_columns.")

    settings = []
    for metric, setting in zip(metric_columns, opt_metric_settings):
        setting = dict(setting)
        if "opt_direct" not in setting:
            raise ValueError(f"Missing opt_direct for HV metric '{metric}'.")
        if "opt_range" not in setting:
            raise ValueError(f"Missing theoretical opt_range for HV metric '{metric}'.")
        if setting["opt_direct"] not in {"max", "min"}:
            raise ValueError(f"Unknown opt_direct for HV metric '{metric}'.")

        opt_range = setting["opt_range"]
        if not isinstance(opt_range, Sequence) or len(opt_range) != 2:
            raise ValueError(f"opt_range for HV metric '{metric}' must be [min, max].")
        if float(opt_range[0]) == float(opt_range[1]):
            raise ValueError(f"opt_range for HV metric '{metric}' cannot have zero width.")
        setting["opt_range"] = [float(opt_range[0]), float(opt_range[1])]
        settings.append(setting)
    return settings


def _draw_frontier_line(
    ax,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_direction: str,
    color: str,
    label: str | None,
    zorder: int,
) -> None:
    if df.empty:
        return
    ascending = x_direction == "min"
    sorted_df = df.sort_values(x_col, ascending=ascending)
    ax.plot(
        sorted_df[x_col],
        sorted_df[y_col],
        color=color,
        linewidth=2,
        alpha=0.9,
        label=label,
        zorder=zorder,
    )


def _build_feature_matrix(df: pd.DataFrame, feature_columns: Sequence[str]) -> np.ndarray:
    if not feature_columns:
        raise ValueError("No feature columns found for dimensionality reduction.")

    feature_df = df[list(feature_columns)].copy()
    numeric = feature_df.select_dtypes(include=[np.number])
    categorical = feature_df.drop(columns=list(numeric.columns), errors="ignore")

    parts = []
    if not numeric.empty:
        numeric = numeric.apply(pd.to_numeric, errors="coerce")
        numeric = numeric.fillna(numeric.median(numeric_only=True)).fillna(0.0)
        parts.append(numeric)
    if not categorical.empty:
        parts.append(pd.get_dummies(categorical.fillna("missing"), drop_first=False))

    matrix_df = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=df.index)
    if matrix_df.empty:
        raise ValueError("Feature columns could not be converted into numeric values.")

    matrix = matrix_df.to_numpy(dtype=float)
    std = matrix.std(axis=0)
    std[std == 0] = 1.0
    return (matrix - matrix.mean(axis=0)) / std


def _reduce_to_2d(
    matrix: np.ndarray,
    method: str,
    random_state: int,
    fallback_to_pca: bool,
) -> np.ndarray:
    method = method.lower()
    if matrix.shape[0] < 2:
        return np.column_stack([np.zeros(matrix.shape[0]), np.zeros(matrix.shape[0])])

    def pca_embedding() -> np.ndarray:
        from sklearn.decomposition import PCA

        n_components = min(2, matrix.shape[0], matrix.shape[1])
        return PCA(n_components=n_components, random_state=random_state).fit_transform(matrix)

    if method == "pca":
        embedding = pca_embedding()
    elif method == "tsne":
        from sklearn.manifold import TSNE

        perplexity = max(1, min(30, matrix.shape[0] - 1))
        embedding = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="random",
            random_state=random_state,
        ).fit_transform(matrix)
    elif method == "umap":
        try:
            from umap import UMAP
        except ImportError as exc:
            if fallback_to_pca:
                embedding = pca_embedding()
            else:
                raise ImportError("Install umap-learn to use method='umap'.") from exc
        else:
            embedding = UMAP(
                n_components=2,
                random_state=random_state,
            ).fit_transform(matrix)
    else:
        raise ValueError("method must be one of 'pca', 'tsne', or 'umap'.")

    if embedding.shape[1] == 1:
        embedding = np.column_stack([embedding[:, 0], np.zeros(embedding.shape[0])])
    return embedding


def _completed_mask(
    full_df: pd.DataFrame,
    completed_data: pd.DataFrame | str | Path | None,
    completed_indices: Iterable[int] | None,
    id_col: str | None,
) -> np.ndarray:
    mask = np.zeros(len(full_df), dtype=bool)

    if completed_indices is not None:
        valid_indices = [idx for idx in completed_indices if idx in full_df.index]
        mask[full_df.index.isin(valid_indices)] = True

    if completed_data is None:
        return mask

    completed_df = _load_dataframe(completed_data)
    if id_col and id_col in full_df.columns and id_col in completed_df.columns:
        completed_ids = set(completed_df[id_col].dropna())
        mask |= full_df[id_col].isin(completed_ids).to_numpy()
        return mask

    common_cols = [col for col in completed_df.columns if col in full_df.columns]
    if not common_cols:
        return mask

    full_keys = pd.MultiIndex.from_frame(full_df[common_cols].astype(str))
    completed_keys = pd.MultiIndex.from_frame(completed_df[common_cols].astype(str))
    mask |= full_keys.isin(completed_keys)
    return mask


def _save_figure(fig, save_path: str | Path | None) -> None:
    if save_path is None:
        return
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")


def _resolve_separate_save_paths(
    save_path: str | Path | None,
    metric_columns: Sequence[str],
    default_prefix: str,
) -> dict[str, Path | None]:
    if save_path is None:
        return {metric: None for metric in metric_columns}

    path = Path(save_path)
    if path.suffix and len(metric_columns) == 1:
        return {metric_columns[0]: path}

    if path.suffix:
        return {
            metric: path.with_name(f"{path.stem}_{_safe_filename(metric)}{path.suffix}")
            for metric in metric_columns
        }

    return {
        metric: path / f"{default_prefix}_{_safe_filename(metric)}.png"
        for metric in metric_columns
    }


def _safe_filename(value: str) -> str:
    safe = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in str(value))
    return safe.strip("_") or "metric"


def _deduplicate_legend(ax) -> None:
    handles, labels = ax.get_legend_handles_labels()
    unique = {}
    for handle, label in zip(handles, labels):
        if label and not label.startswith("_") and label not in unique:
            unique[label] = handle
    if unique:
        ax.legend(unique.values(), unique.keys(), frameon=False)


def _palette_for(labels: Sequence[str], colors: Sequence[str]) -> dict[str, str]:
    return {label: colors[i % len(colors)] for i, label in enumerate(labels)}
