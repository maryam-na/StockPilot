"""Minimal multipage Streamlit entrypoint for StockPilot."""

import streamlit as st

from stockpilot.ui.pages.constrained_optimization import (
    render as render_constrained_optimization,
)
from stockpilot.ui.pages.data_methodology import render as render_data_methodology
from stockpilot.ui.pages.final_holdout_results import (
    render as render_final_holdout_results,
)
from stockpilot.ui.pages.forecast_explorer import render as render_forecast_explorer
from stockpilot.ui.pages.inventory_simulator import render as render_inventory_simulator
from stockpilot.ui.pages.model_evaluation import render as render_model_evaluation
from stockpilot.ui.pages.overview import render as render_overview
from stockpilot.ui.pages.replenishment_recommendations import (
    render as render_replenishment_recommendations,
)
from stockpilot.ui.pages.service_cost_tradeoff import (
    render as render_service_cost_tradeoff,
)
from stockpilot.ui.pages.uncertainty_evaluation import (
    render as render_uncertainty_evaluation,
)

PAGE_TITLES: tuple[str, ...] = (
    "Executive Overview",
    "Forecast Explorer",
    "Model Evaluation",
    "Uncertainty Evaluation",
    "Inventory Simulator",
    "Service–Cost Trade-off",
    "Replenishment Recommendations",
    "Constrained Optimization",
    "Final Holdout Results",
    "Data and Methodology",
)


def main() -> None:
    """Run the Streamlit navigation shell."""
    st.set_page_config(page_title="StockPilot", page_icon="SP", layout="wide")
    executive_overview = st.Page(
        render_overview,
        title="Executive Overview",
        url_path="executive-overview",
    )
    forecast_explorer = st.Page(
        render_forecast_explorer,
        title="Forecast Explorer",
        url_path="forecast-explorer",
    )
    model_evaluation = st.Page(
        render_model_evaluation,
        title="Model Evaluation",
        url_path="model-evaluation",
    )
    uncertainty_evaluation = st.Page(
        render_uncertainty_evaluation,
        title="Uncertainty Evaluation",
        url_path="uncertainty-evaluation",
    )
    inventory_simulator = st.Page(
        render_inventory_simulator,
        title="Inventory Simulator",
        url_path="inventory-simulator",
    )
    service_cost_tradeoff = st.Page(
        render_service_cost_tradeoff,
        title="Service–Cost Trade-off",
        url_path="service-cost-tradeoff",
    )
    replenishment_recommendations = st.Page(
        render_replenishment_recommendations,
        title="Replenishment Recommendations",
        url_path="replenishment-recommendations",
    )
    constrained_optimization = st.Page(
        render_constrained_optimization,
        title="Constrained Optimization",
        url_path="constrained-optimization",
    )
    final_holdout_results = st.Page(
        render_final_holdout_results,
        title="Final Holdout Results",
        url_path="final-holdout-results",
    )
    data_methodology = st.Page(
        render_data_methodology,
        title="Data and Methodology",
        url_path="data-methodology",
    )
    navigation = st.navigation(
        [
            executive_overview,
            forecast_explorer,
            model_evaluation,
            uncertainty_evaluation,
            inventory_simulator,
            service_cost_tradeoff,
            replenishment_recommendations,
            constrained_optimization,
            final_holdout_results,
            data_methodology,
        ],
    )
    navigation.run()


if __name__ == "__main__":
    main()
