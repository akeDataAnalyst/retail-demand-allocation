# **Gulf Tourism-Sensitive Demand Forecasting & Scarcity-Aware Allocation Planner**

## **Description**
An end-to-end luxury retail demand forecasting, scarcity-aware allocation, and geopolitical tourism shock simulation platform modeled for Gulf Cooperation Council (GCC) operations across six boutiques (Dubai Mall, Mall of the Emirates, Abu Dhabi, Kuwait, Doha, and Bahrain) supplied via a central Dubai Logistics Distribution Center (LDC). Developed by Aklilu Abera, the project combines modular Python analytics pipelines, five documented Jupyter notebooks, YAML policy/scenario governance, and a dark-themed Streamlit planning command center.

## **Problem**
Standard retail forecasting and unconstrained replenishment break down in high-scarcity luxury retail:
* **Demand Censoring:** Stockouts (`stockout_flag == 1`) and weekly allocation ceilings (`allocation_cap_units`) mask true client appetite in historical POS records, causing models trained on raw sales to systematically under-forecast high-desirability *Métiers* and flagship stores.
* **Scarcity & Exclusivity Tension:** Artisanal production limits, `Client_Specific` reservations, *Podium/Preview* cycles, store backroom constraints, and per-boutique caps mean allocation must balance client coverage, brand exclusivity, and controlled availability rather than chasing raw volume.
* **Tourism & Geopolitical Volatility:** Flagship Gulf tourist malls (`DXB_DM`, `DXB_MOE`) are highly exposed to swings in international arrivals, flight capacity, and mall footfall, whereas local-VIP boutiques (`AUH_GAM`, `KWI_AVN`, `DOH_PVD`, `BAH_MOD`) and resilient *Métiers* (`Leather Goods`, `Jewelry`, `Watches`, `Ready-to-Wear`, `Home & Equestrian`) anchor baseline demand during regional shocks.

## **Solution**
The platform implements a four-layer analytical and decision-support architecture inside `hermes-gulf-demand-allocation`:
1. **Data Generation & Policy Governance (`config/`, `src/data_generator.py`, Notebook 01):** Generates 156 weeks of multi-store, multi-SKU luxury demand, supply constraints, seasonality (Ramadan/Eid, winter peak, year-end gifting), and GCC tourism/footfall/flight signals governed by `stores.yaml`, `scarcity_policy.yaml`, and `scenarios.yaml`.
2. **Demand Uncensoring & Feature Engineering (`src/features.py`, Notebook 02):** Recovers right-censored demand from stockouts and allocation caps, computes leak-safe lag/rolling features, and engineers store-weighted tourism and footfall interaction signals.
3. **Multi-Tier Forecasting & Backtesting (`src/forecaster.py`, Notebook 03):** Benchmarks **Seasonal Naive**, **Moving Average**, and **Holt-Winters Exponential Smoothing** against **LightGBM P10 / P50 / P90 quantile regression** models, evaluating **WMAPE**, **Forecast Accuracy (`1 - WMAPE`)**, **Forecast Bias**, and empirical quantile coverage.
4. **Scarcity Allocation, Shock Simulation & Planner UI (`src/allocator.py`, `src/shock_simulator.py`, `src/kpis.py`, Notebooks 04–05, `app/streamlit_app.py`):** Selects `P10`, `P50`, or `P90` forecasts per scarcity tier and peak window, runs a priority waterfall (`Client_Specific` ring-fencing, minimum presentation floors, composite store priority scoring, cap/stockroom checks, and LDC VIP holdbacks), supports manual planner overrides with CSV export, simulates geopolitical tourism shocks (such as `-40%` tourism / `-30%` mall traffic), and evaluates the four-part luxury planning trade-off summary.

## **Tech Stack**
* **Languages & Core Data:** Python, Pandas, NumPy, SciPy, Statsmodels, LightGBM, Apache Parquet (`pyarrow`), YAML
* **Visualization & Interactive App:** Streamlit, Plotly
* **Workflow & Tooling:** Jupyter Notebook, Git/GitHub, VS Code / Windows Command Prompt (`cmd`)

## **Recommendations**
* **Pair Quantile Forecasts with Scarcity Tiers:** Use conservative **P10** forecasts to discipline scarce `Icon_High_Desirability` and `End_of_Life` allocations and protect exclusivity, while using **P50** and peak **P90** forecasts to guide replenishable `Core_Permanent` stock during Ramadan/Eid, winter, and year-end gifting peaks.
* **Ring-Fence Client Demand & Retain LDC Buffers:** Protect confirmed `Client_Specific` reservations and keep an explicit LDC holdback (`ldc_holdback_units`) so high-equity local clients and cross-border GCC boutiques (`Kuwait`, `Doha`, `Bahrain`) remain buffered against customs lead times and stockroom limits.
* **Shift Supply Toward Local-VIP Resilience Under Tourism Shocks:** When tourism arrivals, flight capacity, or mall footfall drop sharply in tourist-heavy flagships (`Dubai Mall`, `Mall of the Emirates`), re-weight scarce supply toward local-VIP stores and resilient *Métiers* (`Leather Goods`, `Jewelry`, `Watches`, `Ready-to-Wear`, `Home & Equestrian`) to curb over-exposure and sleeping stock.
* **Maintain Human-in-the-Loop Override Audits:** Use automated waterfall allocations as the baseline recommendation while requiring planners to review `over_exposure_flag` cap breaches, `final_unmet_demand`, and the four-part trade-off scorecard (**Sales Opportunity vs. Unmet Demand**, **Exclusivity & Over-Exposure Risk**, **Inventory Holding & Sleeping Stock Cost**, and **LDC & Cross-Border Customs Feasibility**) before finalizing weekly dispatches.