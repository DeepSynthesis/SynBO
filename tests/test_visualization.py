import matplotlib
import pandas as pd

matplotlib.use("Agg")

from matplotlib import pyplot as plt

from synbo.utils.visualization import (
    plot_hypervolume_history,
    plot_optimization_history,
    plot_pareto_frontier,
    umap_visualization,
)


def test_visualization_helpers_create_expected_plots(tmp_path):
    history = pd.DataFrame(
        {
            "batch": [0, 0, 1, 1, 2],
            "index": [0, 1, 2, 3, 4],
            "ligand": ["L1", "L2", "L1", "L3", "L2"],
            "solvent": ["S1", "S1", "S2", "S2", "S3"],
            "yield": [10.0, 12.0, 18.0, 16.0, 21.0],
            "cost": [0.50, 0.45, 0.40, 0.28, 0.34],
        }
    )
    full_space = pd.DataFrame(
        {
            "index": [0, 1, 2, 3, 4, 5],
            "ligand": ["L1", "L2", "L1", "L3", "L2", "L4"],
            "solvent": ["S1", "S1", "S2", "S2", "S3", "S1"],
            "temperature": [25, 35, 45, 55, 65, 75],
            "yield": [10.0, 12.0, 18.0, 16.0, 21.0, 19.0],
            "cost": [0.50, 0.45, 0.40, 0.28, 0.34, 0.60],
        }
    )

    history_dir = tmp_path / "history"
    history_figures = plot_optimization_history(
        history,
        metric_columns=["yield", "cost"],
        directions={"yield": "max", "cost": "min"},
        save_path=history_dir,
    )
    assert (history_dir / "optimization_history_yield.png").exists()
    assert (history_dir / "optimization_history_cost.png").exists()
    assert set(history_figures) == {"yield", "cost"}
    for fig, _ in history_figures.values():
        plt.close(fig)

    hv_path = tmp_path / "hypervolume.png"
    fig, ax, hv_df = plot_hypervolume_history(
        history,
        metric_columns=["yield", "cost"],
        opt_metric_settings=[
            {"opt_direct": "max", "opt_range": [0, 100]},
            {"opt_direct": "min", "opt_range": [0, 1]},
        ],
        save_path=hv_path,
    )
    assert hv_path.exists()
    assert list(hv_df["batch"]) == [0.0, 1.0, 2.0]
    assert len(ax.lines) >= 1
    plt.close(fig)

    pareto_path = tmp_path / "pareto.png"
    fig, ax, pareto_df = plot_pareto_frontier(
        history,
        metric_columns=["yield", "cost"],
        directions=["max", "min"],
        full_space=full_space,
        save_path=pareto_path,
    )
    assert pareto_path.exists()
    assert set(pareto_df["index"]) == {3, 4}
    assert len(ax.collections) >= 3
    plt.close(fig)

    embedding_path = tmp_path / "embedding.png"
    fig, ax, embedding_df = umap_visualization(
        full_space,
        completed_data=history[["index", "ligand", "solvent"]],
        starting_data=history.loc[history["batch"] == 0, ["index"]],
        feature_columns=["ligand", "solvent", "temperature"],
        method="pca",
        save_path=embedding_path,
    )
    assert embedding_path.exists()
    assert embedding_df.shape == (6, 4)
    assert embedding_df["starting"].sum() == 2
    assert embedding_df["completed"].sum() == 5
    assert len(ax.collections) == 3
    plt.close(fig)
