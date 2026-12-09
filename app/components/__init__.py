"""UI components: Gulf Demand & Scarcity Allocation Planner."""

from app.components.allocation_matrix import render_allocation_matrix
from app.components.kpi_cards import render_kpi_overview
from app.components.shock_view import render_shock_simulator
from app.components.tradeoff_panel import render_tradeoff_panel

__all__ = [
    "render_kpi_overview",
    "render_allocation_matrix",
    "render_shock_simulator",
    "render_tradeoff_panel",
]