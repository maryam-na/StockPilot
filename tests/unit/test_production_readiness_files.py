from pathlib import Path

PROTECTED_EXECUTION_TOKENS = (
    "run_final_evaluation",
    "lock_final_evaluation",
    "portfolio-all",
    "candidate-backtest-portfolio",
    "probabilistic-backtest-portfolio",
    "inventory-simulation-portfolio",
    "policy-analysis-portfolio",
    "optimization-portfolio",
    "run_candidate_backtest",
    "run_probabilistic_backtest",
    "run_inventory_simulation",
    "run_inventory_policy_analysis",
    "run_replenishment_optimization",
)


def test_ci_workflow_runs_quality_checks_only() -> None:
    workflow = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")

    assert "uv run ruff format --check ." in workflow
    assert "uv run ruff check ." in workflow
    assert "uv run mypy src/stockpilot" in workflow
    assert "uv run pytest" in workflow
    assert "run_documentation_metrics --check" in workflow
    assert "m5_final_results_summary.json" in workflow
    assert "m5_portfolio_sensitivity_summary.json" in workflow
    assert "Skipping generated documentation metrics check" in workflow

    for token in PROTECTED_EXECUTION_TOKENS:
        assert token not in workflow


def test_docker_packaging_excludes_raw_data_and_scientific_reruns() -> None:
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    dockerignore = Path(".dockerignore").read_text(encoding="utf-8")

    assert "COPY data/processed ./data/processed" in dockerfile
    assert "COPY .streamlit ./.streamlit" in dockerfile
    assert "streamlit" in dockerfile
    assert "data/raw" not in dockerfile
    assert "data/raw" in dockerignore
    assert "data/raw/**" in dockerignore

    for token in PROTECTED_EXECUTION_TOKENS:
        assert token not in dockerfile


def test_service_design_documents_batch_boundaries() -> None:
    service_design = Path("docs/SERVICE_DESIGN.md").read_text(encoding="utf-8")

    assert "artifact-driven batch decision support" in service_design
    assert "does not run expensive scientific pipelines" in service_design
    assert "excludes `data/raw`" in service_design
    assert "no holdout-driven model reselection" in service_design


def test_decision_science_framework_covers_b2b_decision_gaps() -> None:
    framework = Path("docs/DECISION_SCIENCE_FRAMEWORK.md").read_text(encoding="utf-8")

    required_phrases = (
        "B2B replenishment decision problem",
        "Decision Contract",
        "Offline Metrics and Business KPIs",
        "Synthetic Versus Real Operational Data",
        "Human-in-the-Loop Workflow",
        "Offline-to-Online Evaluation Plan",
        "Monitoring Signals",
        "Optimization Interpretation",
        "Selection Regret and Next Experiment",
        "no automatic purchase-order submission",
        "no claimed measured business savings",
        "no final-holdout-driven retuning",
    )

    for phrase in required_phrases:
        assert phrase in framework


def test_release_audit_tracks_decision_science_documentation() -> None:
    release_audit = Path("src/stockpilot/release_audit.py").read_text(encoding="utf-8")

    assert "docs/DECISION_SCIENCE_FRAMEWORK.md" in release_audit
