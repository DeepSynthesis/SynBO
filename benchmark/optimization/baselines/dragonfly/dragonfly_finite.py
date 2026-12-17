"""Internal finite-table adapter for Dragonfly's Euclidean GP bandit.

The optimiser receives descriptors and candidate IDs, never the oracle table.
GP fitting, hyperparameter sampling, acquisition allocation and batch
hallucination use Dragonfly; acquisition maximisation enumerates actual rows.
"""
from argparse import Namespace
import math

import numpy as np
from dragonfly.exd.domains import EuclideanDomain
from dragonfly.exd.experiment_caller import EuclideanFunctionCaller
from dragonfly.opt import gp_bandit, gpb_acquisitions

# dragonfly-opt 0.1.7 uses this alias, removed in NumPy 2.
if not hasattr(np, "math"):
    np.math = math


class FiniteCandidateGPBandit(gp_bandit.EuclideanGPBandit):
    """Track finite candidates and preserve query metadata through feedback."""

    def __init__(self, features, candidate_ids, options=None):
        self.features = np.array(features, dtype=float, copy=True)
        self.candidate_ids = list(candidate_ids)
        if (self.features.ndim != 2 or min(self.features.shape) == 0
                or len(self.candidate_ids) != len(self.features)):
            raise ValueError("Expected a nonempty feature matrix with one ID per row")
        if not np.isfinite(self.features).all() or np.any(
                (self.features < 0) | (self.features > 1)):
            raise ValueError("Candidate features must be finite and normalised to [0, 1]")
        self.position_by_index = {idx: pos for pos, idx in enumerate(self.candidate_ids)}
        if len(self.position_by_index) != len(self.candidate_ids):
            raise ValueError("Candidate IDs must be unique")
        self.available = np.ones(len(self.features), dtype=bool)
        self.pending = {}
        self.observed = set()
        self.model_build_count = 0
        self.last_fit_observation_count = 0
        settings = {
            "init_capital": None, "num_init_evals": 0,
            "acq": "ei-ucb-ttei", "use_same_bandwidth": True,
            # Refit hyperparameters during the short, 20-observation benchmark.
            "build_new_model_every": 5, "handle_parallel": "halluc",
        }
        settings.update(options or {})
        if not set(settings["acq"].split("-")).issubset({"ei", "ucb", "ttei"}):
            raise ValueError("Finite acquisition search supports ei, ucb and ttei")
        if settings["build_new_model_every"] <= 0:
            raise ValueError("build_new_model_every must be positive")
        domain = EuclideanDomain([[0.0, 1.0]] * self.features.shape[1])
        super().__init__(EuclideanFunctionCaller(None, domain),
                         options=settings, ask_tell_mode=True)
        self.initialise()

    def _prepare_gp(self):
        n_observed = len(self.observed)
        if (self.model_build_count == 0 or n_observed - self.last_fit_observation_count
                >= self.options.build_new_model_every):
            self._build_new_model()
            self.model_build_count += 1
            self.last_fit_observation_count = n_observed
        self._set_next_gp()
        # Dragonfly only synchronises sampled GPs here. Cached ML GPs also need
        # all observations received while other hyperparameter samples were used.
        self._child_set_gp_data(self._get_gp_reg_data())

    @staticmethod
    def _ei(mean, std, reference):
        delta = mean - reference
        result = np.maximum(delta, 0.0)
        positive = std > 0
        result[positive] = std[positive] * gpb_acquisitions._expected_improvement_for_norm_diff(
            delta[positive] / std[positive])
        return result

    @staticmethod
    def _argmax(values):
        if not np.isfinite(values).all():
            raise RuntimeError("Dragonfly produced non-finite acquisition values")
        # Break exact ties without favouring the input table's row ordering.
        return int(np.random.choice(np.flatnonzero(values == values.max())))

    def _acquisition_values(self, positions, acquisition):
        ancillary = self._get_ancillary_data_for_acquisition(acquisition)
        evaluate = gpb_acquisitions._get_gp_eval_for_parallel_strategy(
            self.gp, ancillary, "std")
        # Dragonfly constructs a full test covariance, even for marginal std.
        predictions = [evaluate(self.features[positions[start:start + 256]])
                       for start in range(0, len(positions), 256)]
        mean = np.concatenate([p[0] for p in predictions])
        std = np.concatenate([p[1] for p in predictions])
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise RuntimeError("Dragonfly produced non-finite posterior predictions")
        if acquisition == "ucb":
            beta = gpb_acquisitions._get_ucb_beta_th(
                gpb_acquisitions._get_gp_ucb_dim(self.gp), ancillary.t)
            return mean + beta * std
        values = self._ei(mean, std, ancillary.curr_max_val)
        if acquisition == "ttei" and np.random.random() >= 0.5:
            reference = self._argmax(values)
            values = self._ei(mean, np.sqrt(std**2 + std[reference]**2), mean[reference])
        return values

    def _register(self, idx, qinfo):
        self._dispatch_single_experiment_ask_tell_mode(qinfo)
        self.step_idx += 1
        self.pending[idx] = qinfo
        self.available[self.position_by_index[idx]] = False

    def ask_index(self):
        positions = np.flatnonzero(self.available)
        if not len(positions):
            raise ValueError("No untested candidates remain")
        if self.observed:
            self._prepare_gp()
            acquisition = self._get_next_acq()
            values = self._acquisition_values(positions, acquisition)
            position = int(positions[self._argmax(values)])
            qinfo = Namespace(curr_acq=acquisition,
                              hp_tune_method=self.gp_processor.hp_tune_method)
        else:
            position = int(np.random.choice(positions))
            qinfo = Namespace()
        idx = self.candidate_ids[position]
        qinfo.point = self.features[position].copy()
        qinfo.gp_observations = len(self.observed)
        qinfo.model_builds = self.model_build_count
        self._register(idx, qinfo)
        return idx

    def tell_indices(self, observations):
        observations = list(observations)
        ids = [idx for idx, _ in observations]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate candidate IDs in feedback")
        for idx, value in observations:
            if idx not in self.position_by_index or idx in self.observed:
                raise ValueError(f"Unknown or already observed candidate: {idx}")
            if not np.isfinite(float(value)):
                raise ValueError(f"Non-finite observation for candidate {idx}")
        for idx, value in observations:
            if idx not in self.pending:
                # Externally supplied warm-start observations use the same ledger.
                self._register(idx, Namespace(point=self.features[
                    self.position_by_index[idx]].copy()))
            qinfo = self.pending.pop(idx)
            qinfo.val = qinfo.true_val = float(value)
            self._update_history(qinfo)
            self._remove_from_in_progress(qinfo)
            self.observed.add(idx)
            self.num_completed_evals += 1
        if getattr(self, "gp", None) is not None:
            self._child_set_gp_data(self._get_gp_reg_data())
