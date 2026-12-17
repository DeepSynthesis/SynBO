import json

import pandas as pd

from synbo import ListReporter, ReactionOptimizer


def test_reaction_optimizer_emits_structured_reporter_events(tmp_path):
    reporter = ListReporter()
    optimizer = ReactionOptimizer(
        opt_metrics=["yield"],
        opt_type="init",
        progress_level=0,
        save_dir=tmp_path,
        reporter=reporter,
    )

    optimizer.load_rxn_space({"solvent": ["THF", "DMF"], "base": ["K2CO3", "Cs2CO3"]})
    optimizer.load_desc()
    optimizer.initialize(batch_size=2, sampling_method="random", refine_desc="none")
    result_path = optimizer.save_results(filetype="json")

    assert result_path.exists()
    assert all(isinstance(event, dict) for event in reporter.events)
    assert any(event["type"] == "progress_start" and event["stage"] == "initialization" for event in reporter.events)
    assert any(event["type"] == "progress_end" and event["stage"] == "initialization" for event in reporter.events)
    assert any(event["level"] == "success" and event["stage"] == "export" for event in reporter.events)

    json.dumps(reporter.events)


def test_callable_reporter_receives_event_dicts(tmp_path):
    events = []
    optimizer = ReactionOptimizer(
        opt_metrics=["yield"],
        opt_type="init",
        progress_level=0,
        save_dir=tmp_path,
        reporter=events.append,
    )

    optimizer.load_rxn_space({"solvent": ["THF", "DMF"]})

    assert events
    assert isinstance(events[0], dict)
    assert {"type", "stage", "message", "level"} <= set(events[0])


def test_optimization_path_emits_progress_events_without_web_dependencies(tmp_path):
    reporter = ListReporter()
    optimizer = ReactionOptimizer(
        opt_metrics=["yield"],
        opt_type="auto",
        progress_level=0,
        save_dir=tmp_path,
        reporter=reporter,
    )
    optimizer.load_rxn_space({"solvent": ["A", "B", "C"]})
    optimizer.load_desc()
    optimizer.load_prev_rxn(pd.DataFrame({"batch": [0], "solvent": ["A"], "yield": [10.0]}))

    optimizer.optimize(batch_size=1, optimize_method="random_select")

    assert any(event["type"] == "progress_start" and event["stage"] == "optimization" for event in reporter.events)
    assert any(event["type"] == "progress_end" and event["stage"] == "optimization" for event in reporter.events)
    assert any(event["stage"] == "optimization.random_select" and event["level"] == "success" for event in reporter.events)
