
from pathlib import Path
from dataclasses import replace, asdict
from itertools import product
import json

import pandas as pd

from inventory_decision import (
    DEFAULT_PARAMS,
    MODELS,
    make_inventory_decision
)


# =========================================================
# 1. Configuration
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(exist_ok=True)

# Keep preliminary output files intact.
RESULTS = OUTPUTS / "experiment_v2"
RESULTS.mkdir(exist_ok=True)

VALIDATION_START = "2024-07"
VALIDATION_END = "2024-12"

TEST_START = "2025-01"
TEST_END = "2025-12"


# =========================================================
# 2. Load datasets
# =========================================================

def load_data():

    inventory = pd.read_csv(
        OUTPUTS / "integrated_inventory_data.csv"
    )

    sku_master = pd.read_csv(
        DATA / "sku_master.csv"
    )

    inventory["month"] = pd.PeriodIndex(
        inventory["month"],
        freq="M"
    )

    inventory["as_of_date"] = pd.to_datetime(
        inventory["as_of_date"]
    )

    sku_master["launch_month"] = (
        pd.to_datetime(
            sku_master["launch_date"]
        ).dt.to_period("M")
    )

    inventory = inventory.sort_values(
        ["sku_id", "month"]
    )

    assert not inventory.duplicated(
        ["sku_id", "month"]
    ).any()

    assert not sku_master[
        "sku_id"
    ].duplicated().any()

    assert not any(
        col.startswith("sim_")
        for col in inventory.columns
    )

    # All SKUs currently have one-month lead time.

    assert (
        sku_master["lead_time_months"] == 1
    ).all(), (
        "This prototype assumes one-month lead time."
    )

    return inventory, sku_master


# =========================================================
# 3. Simulate one SKU
# =========================================================

def simulate_sku(
    model,
    sku,
    inventory,
    sku_master,
    start_month,
    end_month,
    params
):

    start = pd.Period(
        start_month,
        freq="M"
    )

    end = pd.Period(
        end_month,
        freq="M"
    )

    sku_data = (
        inventory[
            inventory["sku_id"] == sku
        ]
        .sort_values("month")
        .set_index("month")
    )

    master = (
        sku_master
        .set_index("sku_id")
        .loc[sku]
    )

    launch_month = master["launch_month"]

    unit_cost = float(
        master["unit_cost"]
    )

    selling_price = float(
        master["selling_price"]
    )

    holding_cost_per_unit = float(
        master["monthly_holding_cost_per_unit"]
    )

    lead_time = int(
        master["lead_time_months"]
    )

    is_old_generation = pd.notna(
        master["new_sku_id"]
    )

    successor_launch = None

    if is_old_generation:

        successor = str(
            master["new_sku_id"]
        )

        successor_launch = (
            sku_master
            .set_index("sku_id")
            .loc[successor, "launch_month"]
        )

    # Initialise all models from the same
    # historical inventory state.

    initial_month = start - 1

    initial_row = sku_data.loc[
        initial_month
    ]

    on_hand = int(
        initial_row["ending_inventory"]
    )

    outstanding = int(
        initial_row[
            "historical_on_order_end_of_month"
        ]
    )

    demand_history = (
        sku_data.loc[
            (sku_data.index < start)
            & (sku_data.index >= launch_month),
            "demand"
        ]
        .astype(float)
        .tolist()
    )

    current_status = "ACTIVE"

    phaseout_months = 0

    results = []

    # =====================================================
    # Monthly simulation
    # =====================================================

    for month in pd.period_range(
        start,
        end,
        freq="M"
    ):

        if month < launch_month:
            continue

        # Receive committed orders before the current decision.
        beginning_inventory = on_hand
        receipts = outstanding
        available_inventory = beginning_inventory + receipts

        # Decisions use information from the
        # previous completed month.

        information_month = month - 1
        decision_month = month

        features = sku_data.loc[
            information_month
        ]

        successor_launched = (
            successor_launch is not None
            and successor_launch <= information_month
        )

        previous_status = current_status

        decision = make_inventory_decision(
            model=model,

            demand_history=demand_history,

            on_hand_inventory=available_inventory,

            outstanding_orders=0,

            lead_time=lead_time,

            is_old_generation=is_old_generation,

            successor_launched=successor_launched,

            current_status=current_status,

            phaseout_months=phaseout_months,

            features=features,

            params=params
        )

        current_status = decision[
            "next_status"
        ]

        phaseout_months = decision[
            "next_phaseout_months"
        ]

        # Orders placed now arrive at the next monthly opening.
        order_qty = int(
            decision["replenishment_qty"]
        )

        # Demand is revealed only after the
        # decision has been made.

        actual_demand = int(
            sku_data.loc[month, "demand"]
        )

        liquidation_units = 0

        salvage_revenue = 0.0

        liquidation_loss = 0.0

        discontinuation_cost = 0.0

        # =================================================
        # Product discontinuation
        # =================================================

        if current_status == "DISCONTINUED":

            liquidation_units = (
                available_inventory
            )

            salvage_value = (
                params.salvage_rate
                * unit_cost
            )

            salvage_revenue = (
                liquidation_units
                * salvage_value
            )

            liquidation_loss = (
                liquidation_units
                * unit_cost
                - salvage_revenue
            )

            if previous_status != "DISCONTINUED":

                discontinuation_cost = (
                    params.fixed_discontinuation_cost
                )

            sales = 0

            ending_inventory = 0

            order_qty = 0

        # =================================================
        # Active or phase-out product
        # =================================================

        else:

            sales = min(
                available_inventory,
                actual_demand
            )

            ending_inventory = (
                available_inventory - sales
            )

        # Unfulfilled demand includes demand
        # for discontinued products.

        stockout_units = (
            actual_demand - sales
        )

        sales_revenue = (
            sales * selling_price
        )

        cost_of_goods_sold = (
            sales * unit_cost
        )

        holding_cost = (
            ending_inventory
            * holding_cost_per_unit
        )

        procurement_cost = (
            order_qty * unit_cost
        )

        # Accrual-based inventory profit.
        # Procurement spending is reported
        # separately to avoid double counting COGS.

        profit = (
            sales_revenue

            - cost_of_goods_sold

            - holding_cost

            - liquidation_loss

            - discontinuation_cost
        )

        assert ending_inventory >= 0

        assert stockout_units >= 0

        assert (
            beginning_inventory
            + receipts
            - sales
            - liquidation_units
            == ending_inventory
        )

        results.append({

            "model": model,

            "sku_id": sku,

            "month": str(month),

            "decision_month": str(
                decision_month
            ),

            "information_month": str(information_month),
            "scheduled_arrival_month": str(month + lead_time) if order_qty > 0 else None,

            "action": decision["action"],

            "status": current_status,

            "actual_demand": actual_demand,

            "sales": sales,

            "stockout_units": stockout_units,

            "beginning_inventory": (
                beginning_inventory
            ),

            "receipts": receipts,

            "ending_inventory": (
                ending_inventory
            ),

            "replenishment_qty": order_qty,

            "liquidation_units": (
                liquidation_units
            ),

            "sales_revenue": sales_revenue,

            "procurement_cost": (
                procurement_cost
            ),

            "cost_of_goods_sold": (
                cost_of_goods_sold
            ),

            "holding_cost": holding_cost,

            "salvage_revenue": (
                salvage_revenue
            ),

            "liquidation_loss": (
                liquidation_loss
            ),

            "discontinuation_cost": (
                discontinuation_cost
            ),

            "profit": profit,

            "base_demand_forecast": (
                decision["base_demand_forecast"]
            ),

            "adjusted_demand_forecast": (
                decision[
                    "adjusted_demand_forecast"
                ]
            ),

            "cannibalisation_risk": (
                decision["cannibalisation_risk"]
            ),

            "obsolescence_risk": (
                decision["obsolescence_risk"]
            ),

            "combined_lifecycle_risk": (
                decision[
                    "combined_lifecycle_risk"
                ]
            ),

            "demand_ratio": (
                decision["demand_ratio"]
            )
        })

        # Update the state for the next month.

        on_hand = ending_inventory

        outstanding = order_qty

        # Current realised demand becomes
        # available for subsequent decisions.

        demand_history.append(
            actual_demand
        )

    result_df = pd.DataFrame(results)
    if len(result_df) > 1:
        assert (result_df["receipts"].iloc[1:].to_numpy()
                == result_df["replenishment_qty"].iloc[:-1].to_numpy()).all()
    return result_df


# =========================================================
# 4. Simulate all SKUs
# =========================================================

def simulate_model(
    model,
    inventory,
    sku_master,
    start_month,
    end_month,
    params
):

    results = []

    for sku in sku_master["sku_id"]:

        sku_results = simulate_sku(
            model=model,

            sku=sku,

            inventory=inventory,

            sku_master=sku_master,

            start_month=start_month,

            end_month=end_month,

            params=params
        )

        results.append(
            sku_results
        )

    return pd.concat(
        results,
        ignore_index=True
    )


# =========================================================
# 5. Performance metrics
# =========================================================

def summarise_results(results):

    total_demand = (
        results["actual_demand"].sum()
    )

    total_sales = (
        results["sales"].sum()
    )

    fulfilment_rate = (
        total_sales / total_demand
        if total_demand > 0
        else 1.0
    )

    return {

        "model": results["model"].iloc[0],

        "total_profit": (
            results["profit"].sum()
        ),

        "sales_revenue": (
            results["sales_revenue"].sum()
        ),

        "procurement_cost": (
            results["procurement_cost"].sum()
        ),

        "holding_cost": (
            results["holding_cost"].sum()
        ),

        "liquidation_loss": (
            results["liquidation_loss"].sum()
        ),

        "salvage_revenue": (
            results["salvage_revenue"].sum()
        ),

        "total_demand": total_demand,

        "total_sales": total_sales,

        "stockout_units": (
            results["stockout_units"].sum()
        ),

        "fulfilment_rate_pct": (
            fulfilment_rate * 100
        ),

        "average_ending_inventory": (
            results["ending_inventory"].mean()
        ),

        "total_replenishment": (
            results["replenishment_qty"].sum()
        ),

        "phaseout_sku_months": (
            results["status"] == "PHASE_OUT"
        ).sum(),

        "discontinued_skus": (
            results.loc[
                results["status"]
                == "DISCONTINUED",
                "sku_id"
            ].nunique()
        )
    }


# =========================================================
# 6. Calibrate shared policy parameters
# =========================================================

def calibrate_parameters(
    inventory,
    sku_master
):

    print("\n========== CALIBRATION ==========")

    calibration_rows = []

    best_profit = float("-inf")

    best_params = DEFAULT_PARAMS

    # First calibrate the common inventory
    # parameters using the baseline policy.

    candidates = product(

        [0.0, 0.5, 1.0],

        [0.30, 0.40, 0.50],

        [0.10, 0.20]
    )

    for safety, phaseout, discontinue in candidates:

        params = replace(

            DEFAULT_PARAMS,

            safety_stock_months=safety,

            phaseout_threshold=phaseout,

            discontinue_threshold=discontinue
        )

        results = simulate_model(

            "M1",

            inventory,

            sku_master,

            VALIDATION_START,

            VALIDATION_END,

            params
        )

        summary = summarise_results(
            results
        )

        profit = summary[
            "total_profit"
        ]

        calibration_rows.append({

            "stage": "baseline",

            **asdict(params),

            **summary
        })

        if profit > best_profit:

            best_profit = profit

            best_params = params

    print(
        "Best baseline validation profit:",
        round(best_profit, 2)
    )

    # Calibrate external risk weights using M2.
    # M2 and M3 subsequently share these weights.

    best_external_profit = float("-inf")

    final_params = best_params

    weight_candidates = product(

        [0.0, 0.15, 0.30, 0.45],

        [0.0, 0.15, 0.30, 0.45]
    )

    for cann_weight, obs_weight in weight_candidates:

        params = replace(

            best_params,

            cannibalisation_weight=cann_weight,

            obsolescence_weight=obs_weight
        )

        results = simulate_model(

            "M2",

            inventory,

            sku_master,

            VALIDATION_START,

            VALIDATION_END,

            params
        )

        summary = summarise_results(
            results
        )

        profit = summary[
            "total_profit"
        ]

        calibration_rows.append({

            "stage": "external_weights",

            **asdict(params),

            **summary
        })

        if profit > best_external_profit:

            best_external_profit = profit

            final_params = params

    print(
        "Best M2 validation profit:",
        round(best_external_profit, 2)
    )

    print("\nSelected parameters:")

    for name, value in asdict(
        final_params
    ).items():

        print(f"{name}: {value}")

    pd.DataFrame(
        calibration_rows
    ).to_csv(

        RESULTS / "validation_calibration.csv",

        index=False
    )

    with open(

        RESULTS / "selected_policy_parameters.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            asdict(final_params),

            file,

            indent=4
        )

    return final_params


# =========================================================
# 7. Final testing
# =========================================================

def run_experiment():

    inventory, sku_master = load_data()

    params = calibrate_parameters(

        inventory,

        sku_master
    )

    print("\n========== FINAL TESTING ==========")

    all_results = []

    summaries = []

    for model in MODELS:

        results = simulate_model(

            model,

            inventory,

            sku_master,

            TEST_START,

            TEST_END,

            params
        )

        assert len(results) == 96

        all_results.append(
            results
        )

        summaries.append(
            summarise_results(results)
        )

    detailed_results = pd.concat(

        all_results,

        ignore_index=True
    )

    summary_df = pd.DataFrame(
        summaries
    )

    # All models must face identical demand.

    demand_comparison = (
        detailed_results.pivot(

            index=["sku_id", "month"],

            columns="model",

            values="actual_demand"
        )
    )

    assert (
        demand_comparison["M1"]
        == demand_comparison["M2"]
    ).all()

    assert (
        demand_comparison["M1"]
        == demand_comparison["M3"]
    ).all()

    baseline_profit = summary_df.loc[

        summary_df["model"] == "M1",

        "total_profit"

    ].iloc[0]

    summary_df[
        "profit_difference_vs_M1"
    ] = (

        summary_df["total_profit"]

        - baseline_profit
    )

    if baseline_profit != 0:

        summary_df[
            "profit_improvement_pct"
        ] = (

            summary_df[
                "profit_difference_vs_M1"
            ]

            / abs(baseline_profit)

            * 100
        )

    else:

        summary_df[
            "profit_improvement_pct"
        ] = float("nan")

    detailed_results.to_csv(

        RESULTS / "test_inventory_results.csv",

        index=False
    )

    summary_df.to_csv(

        RESULTS / "model_comparison.csv",

        index=False
    )

    sku_comparison = (

        detailed_results.groupby(

            ["model", "sku_id"],

            as_index=False

        ).agg(

            profit=("profit", "sum"),

            sales=("sales", "sum"),

            stockout_units=(
                "stockout_units", "sum"
            ),

            holding_cost=(
                "holding_cost", "sum"
            ),

            replenishment_qty=(
                "replenishment_qty", "sum"
            )
        )
    )

    sku_comparison.to_csv(

        RESULTS / "sku_level_comparison.csv",

        index=False
    )

    discontinued = detailed_results[

        detailed_results["status"]

        == "DISCONTINUED"
    ]

    discontinuation_dates = (

        discontinued.groupby(

            ["model", "sku_id"],

            as_index=False

        )["month"].min()

        .rename(columns={

            "month": "discontinuation_month"
        })
    )

    discontinuation_dates.to_csv(

        RESULTS / "discontinuation_dates.csv",

        index=False
    )

    print("\n========== MODEL COMPARISON ==========")

    print(

        summary_df.round(4)

        .to_string(index=False)
    )

    print("\n========== DISCONTINUATION DATES ==========")

    if discontinuation_dates.empty:

        print("No products discontinued.")

    else:

        print(

            discontinuation_dates.to_string(

                index=False
            )
        )

    print("\n========== EXPERIMENT CHECKS ==========")

    print(
        "Test observations per model: 96"
    )

    print(
        "Total simulation rows:",
        len(detailed_results)
    )

    print(
        "Common demand scenarios: PASSED"
    )

    print(
        "Inventory balance checks: PASSED"
    )

    print(
        "\nComparative experiment completed."
    )


if __name__ == "__main__":

    run_experiment()
