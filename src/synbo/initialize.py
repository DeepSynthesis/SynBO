from typing import Literal

import numpy as np
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from sklearn.neighbors import NearestNeighbors
from synbo.utils.logger import console
from synbo.utils.reporter import ReporterLike, coerce_reporter, emit_event


class Initializer:
    """Select an initial batch from a discrete reaction space."""

    def __init__(
        self,
        numerical_data: np.ndarray | None = None,
        name_data: np.ndarray | None = None,
        random_seed: int = 42,
        progress_level: int = 2,
        reporter: ReporterLike = None,
    ) -> None:
        if numerical_data is None and name_data is None:
            raise ValueError("Please provide either numerical data or name data")
        if name_data is None:
            raise ValueError("name_data is required to return selected conditions")
        if numerical_data is not None and len(numerical_data) != len(name_data):
            raise ValueError("numerical_data and name_data must contain the same number of rows")

        self.numerical_data = numerical_data
        self.name_data = name_data
        self.random_seed = random_seed
        self.progress_level = progress_level
        self.reporter = coerce_reporter(reporter)

    def sampling(
        self,
        method: Literal["lhs", "sobol", "kmeans", "hypersphere", "random"] = "lhs",
        batch_size: int = 5,
    ) -> np.ndarray:
        """Sample initial conditions using specified method.

        Args:
            method: Sampling strategy to use
            batch_size: Number of samples to generate

        Returns:
            Array of selected condition combinations

        Raises:
            ValueError: If unknown sampling method specified
        """
        if not 0 < batch_size <= len(self.name_data):
            raise ValueError(f"batch_size must be between 1 and {len(self.name_data)}")

        self.batch_size = batch_size
        self.rng = np.random.default_rng(self.random_seed)
        emit_event(
            self.reporter,
            "progress_start",
            "initialization.sampling",
            f"Sampling {batch_size} conditions using {method} method",
            total=batch_size,
            payload={"method": method, "batch_size": batch_size},
        )

        if self.progress_level == 2:
            console.print(f"Sampling {batch_size} conditions using {method} method", style="cyan")

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                task = progress.add_task(f"Sampling with {method}...", total=None)
                selected_indices = self._sample_indices(method)
                progress.update(task, description=f"Sampling complete - {method}")
        else:
            selected_indices = self._sample_indices(method)

        selected_indices = self._unique_indices(selected_indices)
        selected_conditions = self.name_data[selected_indices]
        emit_event(
            self.reporter,
            "progress_end",
            "initialization.sampling",
            f"Sampling complete - {method}",
            current=len(selected_conditions),
            total=batch_size,
            payload={"method": method, "batch_size": batch_size},
        )

        return selected_conditions

    def _sample_indices(self, method: str) -> np.ndarray:
        match method:
            case "lhs":
                return self.lhs_sampling()
            case "sobol":
                return self.sobol_sequence_sampling()
            case "kmeans":
                return self.kmeans_sampling()
            case "hypersphere":
                return self.hypersphere_sampling()
            case "random":
                return self.random_sampling()
            case _:
                raise ValueError(f"Unknown sampling method: {method}")

    def random_sampling(self) -> np.ndarray:
        """Uniformly sample distinct reaction-space rows."""
        return self.rng.choice(len(self.name_data), size=self.batch_size, replace=False)

    def lhs_sampling(self) -> np.ndarray:
        """Return available conditions for Latin-hypercube sampling."""
        if self.numerical_data is None:
            raise ValueError("lhs sampling requires numerical_data")
        # Generate directly instead of relying on pyDOE's process-global RNG.
        lhs_samples = self._latin_hypercube(self.batch_size, self.numerical_data.shape[1])
        data_min = self.numerical_data.min(axis=0)
        data_range = self.numerical_data.max(axis=0) - data_min
        lhs_samples = lhs_samples * np.where(data_range == 0, 1, data_range) + data_min
        nbrs = NearestNeighbors(n_neighbors=1).fit(self.numerical_data)
        _, indices = nbrs.kneighbors(lhs_samples)
        return indices.ravel()

    def kmeans_sampling(self) -> np.ndarray:
        """Return available conditions for k-means sampling."""
        from sklearn.cluster import KMeans

        if self.numerical_data is None:
            raise ValueError("kmeans sampling requires numerical_data")
        kmeans = KMeans(n_clusters=self.batch_size, random_state=self.random_seed).fit(self.numerical_data)
        nbrs = NearestNeighbors(n_neighbors=1).fit(self.numerical_data)
        _, indices = nbrs.kneighbors(kmeans.cluster_centers_)
        return indices.flatten()

    def sobol_sequence_sampling(self) -> np.ndarray:
        """Return available conditions for Sobol sampling."""
        from botorch.utils.sampling import draw_sobol_samples
        import torch

        if self.numerical_data is None:
            raise ValueError("sobol sampling requires numerical_data")
        data = torch.as_tensor(self.numerical_data, dtype=torch.float32)
        lower_bounds, upper_bounds = data.min(dim=0).values, data.max(dim=0).values
        sobol_points = draw_sobol_samples(
            bounds=torch.stack([lower_bounds, upper_bounds]), n=self.batch_size, q=1, seed=self.random_seed
        ).squeeze(1)
        nbrs = NearestNeighbors(n_neighbors=1).fit(data.numpy())
        _, indices = nbrs.kneighbors(sobol_points.numpy())
        return indices.ravel()

    def hypersphere_sampling(self) -> np.ndarray:
        """Return available conditions for hypersphere sampling."""
        if self.numerical_data is None:
            raise ValueError("hypersphere sampling requires numerical_data")
        center = self.numerical_data.mean(axis=0)
        distances = np.linalg.norm(self.numerical_data - center, axis=1)
        return np.argsort(distances)[::-1][: self.batch_size]

    def _unique_indices(self, candidate_indices: np.ndarray) -> np.ndarray:
        """Return unique indices with the requested batch size."""
        selected = list(dict.fromkeys(np.asarray(candidate_indices, dtype=int).ravel()))
        if len(selected) < self.batch_size:
            remaining = np.setdiff1d(np.arange(len(self.name_data)), selected, assume_unique=True)
            selected.extend(self.rng.choice(remaining, self.batch_size - len(selected), replace=False).tolist())
        return np.asarray(selected[: self.batch_size], dtype=int)

    def _latin_hypercube(self, n_samples: int, n_dimensions: int) -> np.ndarray:
        """Generate a reproducible Latin-hypercube design in the unit hypercube."""
        samples = np.empty((n_samples, n_dimensions), dtype=float)
        for dimension in range(n_dimensions):
            samples[:, dimension] = (self.rng.permutation(n_samples) + self.rng.random(n_samples)) / n_samples
        return samples
