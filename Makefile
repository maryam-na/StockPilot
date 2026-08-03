UV_CACHE_DIR ?= .uv-cache
export UV_CACHE_DIR

PORTFOLIO_CONFIG ?= configs/portfolio.yaml
PORTFOLIO_RUNTIME_DIR ?= artifacts/portfolio_runtime

.PHONY: help install lint format typecheck test coverage validate docs-metrics release-audit prepare-demo prepare-base backtest-demo candidate-backtest-demo probabilistic-backtest-demo inventory-simulation-demo inventory-policy-analysis-demo optimization-demo prepare-portfolio baseline-backtest-portfolio candidate-backtest-portfolio probabilistic-backtest-portfolio inventory-simulation-portfolio policy-analysis-portfolio optimization-portfolio portfolio-all app

help:
	@echo "install                         Sync project dependencies"
	@echo "validate                        Run lint, type checks, and tests"
	@echo "docs-metrics                    Regenerate artifact-derived documentation tables"
	@echo "release-audit                   Validate artifact contracts and regenerate release manifest"
	@echo "prepare-demo                    Build small demo prepared data"
	@echo "app                             Start the Streamlit artifact viewer"
	@echo "portfolio-all                   Optional full validation portfolio pipeline"
	@echo "candidate-backtest-portfolio    Optional portfolio forecasting validation"
	@echo "probabilistic-backtest-portfolio Optional portfolio interval validation"
	@echo "inventory-simulation-portfolio  Optional portfolio inventory simulation"
	@echo "policy-analysis-portfolio       Optional portfolio service-cost analysis"
	@echo "optimization-portfolio          Optional portfolio optimization run"
	@echo "No ordinary Makefile target reruns the locked final holdout."

install:
	uv sync --all-groups

lint:
	uv run ruff check .

format:
	uv run ruff format .

typecheck:
	uv run mypy src/stockpilot

test:
	uv run pytest

coverage:
	uv run pytest --cov=stockpilot --cov-report=term-missing

validate: lint typecheck test

docs-metrics:
	uv run python -m stockpilot.pipelines.run_documentation_metrics

release-audit:
	uv run python -m stockpilot.pipelines.run_release_audit

prepare-demo:
	uv run python -m stockpilot.pipelines.prepare_data --config configs/demo.yaml

prepare-base:
	uv run python -m stockpilot.pipelines.prepare_data --config configs/base.yaml

backtest-demo:
	uv run python -m stockpilot.pipelines.run_baseline_backtest --config configs/demo.yaml

candidate-backtest-demo:
	uv run python -m stockpilot.pipelines.run_candidate_backtest --config configs/demo.yaml

probabilistic-backtest-demo:
	uv run python -m stockpilot.pipelines.run_probabilistic_backtest --config configs/demo.yaml

inventory-simulation-demo:
	uv run python -m stockpilot.pipelines.run_inventory_simulation --config configs/demo.yaml

inventory-policy-analysis-demo:
	uv run python -m stockpilot.pipelines.run_inventory_policy_analysis --config configs/demo.yaml

optimization-demo:
	uv run python -m stockpilot.pipelines.run_replenishment_optimization --config configs/demo.yaml

prepare-portfolio:
	@mkdir -p $(PORTFOLIO_RUNTIME_DIR)
	uv run python -m stockpilot.pipelines.run_with_resources --phase prepare_data --output $(PORTFOLIO_RUNTIME_DIR)/m5_portfolio_prepare_data_resources.json --module stockpilot.pipelines.prepare_data -- --config $(PORTFOLIO_CONFIG)

baseline-backtest-portfolio:
	@mkdir -p $(PORTFOLIO_RUNTIME_DIR)
	uv run python -m stockpilot.pipelines.run_with_resources --phase baseline_backtest --output $(PORTFOLIO_RUNTIME_DIR)/m5_portfolio_baseline_backtest_resources.json --module stockpilot.pipelines.run_baseline_backtest -- --config $(PORTFOLIO_CONFIG)

candidate-backtest-portfolio:
	@mkdir -p $(PORTFOLIO_RUNTIME_DIR)
	uv run python -m stockpilot.pipelines.run_with_resources --phase candidate_backtest --output $(PORTFOLIO_RUNTIME_DIR)/m5_portfolio_candidate_backtest_resources.json --module stockpilot.pipelines.run_candidate_backtest -- --config $(PORTFOLIO_CONFIG)

probabilistic-backtest-portfolio:
	@mkdir -p $(PORTFOLIO_RUNTIME_DIR)
	uv run python -m stockpilot.pipelines.run_with_resources --phase probabilistic_backtest --output $(PORTFOLIO_RUNTIME_DIR)/m5_portfolio_probabilistic_backtest_resources.json --module stockpilot.pipelines.run_probabilistic_backtest -- --config $(PORTFOLIO_CONFIG)

inventory-simulation-portfolio:
	@mkdir -p $(PORTFOLIO_RUNTIME_DIR)
	uv run python -m stockpilot.pipelines.run_with_resources --phase inventory_simulation --output $(PORTFOLIO_RUNTIME_DIR)/m5_portfolio_inventory_simulation_resources.json --module stockpilot.pipelines.run_inventory_simulation -- --config $(PORTFOLIO_CONFIG)

policy-analysis-portfolio:
	@mkdir -p $(PORTFOLIO_RUNTIME_DIR)
	uv run python -m stockpilot.pipelines.run_with_resources --phase policy_analysis --output $(PORTFOLIO_RUNTIME_DIR)/m5_portfolio_policy_analysis_resources.json --module stockpilot.pipelines.run_inventory_policy_analysis -- --config $(PORTFOLIO_CONFIG)

optimization-portfolio:
	@mkdir -p $(PORTFOLIO_RUNTIME_DIR)
	uv run python -m stockpilot.pipelines.run_with_resources --phase optimization --output $(PORTFOLIO_RUNTIME_DIR)/m5_portfolio_optimization_resources.json --module stockpilot.pipelines.run_replenishment_optimization -- --config $(PORTFOLIO_CONFIG)

portfolio-all:
	$(MAKE) prepare-portfolio
	$(MAKE) baseline-backtest-portfolio
	$(MAKE) candidate-backtest-portfolio
	$(MAKE) probabilistic-backtest-portfolio
	$(MAKE) inventory-simulation-portfolio
	$(MAKE) policy-analysis-portfolio
	$(MAKE) optimization-portfolio

app:
	uv run streamlit run src/stockpilot/ui/app.py
