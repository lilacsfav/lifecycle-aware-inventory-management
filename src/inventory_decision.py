
from dataclasses import dataclass
from math import ceil, isfinite
from statistics import mean

import pandas as pd


# =========================================================
# 1. Policy parameters
# =========================================================

@dataclass(frozen=True)
class PolicyParameters:

    forecast_window: int = 3

    reference_window: int = 6

    review_period: int = 1

    safety_stock_months: float = 0.5

    cannibalisation_weight: float = 0.30

    obsolescence_weight: float = 0.30

    phaseout_threshold: float = 0.50

    discontinue_threshold: float = 0.20

    minimum_phaseout_months: int = 2

    salvage_rate: float = 0.30

    fixed_discontinuation_cost: float = 0.0


DEFAULT_PARAMS = PolicyParameters()


# =========================================================
# 2. Model definitions
# =========================================================

MODELS = {
    "M1": "Structured inventory baseline",
    "M2": "RAG-LLM enhanced policy",
    "M3": "Knowledge Graph enhanced policy"
}


# =========================================================
# 3. Risk score handling
# =========================================================

def safe_risk(value):

    # Unknown strength is conservatively assigned
    # zero numerical adjustment for this prototype.
    # The original missing value remains in the dataset.

    if value is None or pd.isna(value):
        return 0.0

    value = float(value)

    if not isfinite(value):
        return 0.0

    return min(1.0, max(0.0, value))


def get_external_risks(model, features):

    if model == "M1":

        return 0.0, 0.0

    if model == "M2":

        cannibalisation = safe_risk(
            features["rag_cannibalisation_risk"]
        )

        obsolescence = safe_risk(
            features["rag_obsolescence_risk"]
        )

    elif model == "M3":

        cannibalisation = max(
            safe_risk(
                features["rag_cannibalisation_risk"]
            ),
            safe_risk(
                features["kg_cannibalisation_risk"]
            )
        )

        obsolescence = max(
            safe_risk(
                features["rag_obsolescence_risk"]
            ),
            safe_risk(
                features["kg_obsolescence_risk"]
            )
        )

    else:

        raise ValueError(
            f"Unknown model: {model}"
        )

    return cannibalisation, obsolescence


# =========================================================
# 4. Historical demand forecast
# =========================================================

def forecast_demand(
    demand_history,
    params=DEFAULT_PARAMS
):

    if not demand_history:
        return 0.0

    recent_demand = demand_history[
        -params.forecast_window:
    ]

    return max(
        0.0,
        mean(recent_demand)
    )


# =========================================================
# 5. Lifecycle-adjusted demand
# =========================================================

def adjust_demand(
    demand_forecast,
    cannibalisation,
    obsolescence,
    params=DEFAULT_PARAMS
):

    combined_risk = (
        params.cannibalisation_weight
        * cannibalisation

        + params.obsolescence_weight
        * obsolescence
    )

    combined_risk = min(
        1.0,
        max(0.0, combined_risk)
    )

    adjusted_forecast = (
        demand_forecast
        * (1.0 - combined_risk)
    )

    return adjusted_forecast, combined_risk


# =========================================================
# 6. Reference demand level
# =========================================================

def calculate_reference_demand(
    demand_history,
    params=DEFAULT_PARAMS
):

    if not demand_history:
        return 0.0

    # Use the first six observable post-launch months
    # as the reference demand level.

    reference_history = demand_history[
        :params.reference_window
    ]

    return max(
        0.0,
        mean(reference_history)
    )


# =========================================================
# 7. Replenishment calculation
# =========================================================

def calculate_replenishment(
    adjusted_forecast,
    on_hand_inventory,
    outstanding_orders,
    lead_time,
    params=DEFAULT_PARAMS
):

    safety_stock = (
        params.safety_stock_months
        * adjusted_forecast
    )

    target_inventory = (
        (lead_time + params.review_period)
        * adjusted_forecast
        + safety_stock
    )

    inventory_position = (
        on_hand_inventory
        + outstanding_orders
    )

    replenishment_qty = max(
        0,
        ceil(
            target_inventory
            - inventory_position
        )
    )

    return {
        "safety_stock": safety_stock,

        "target_inventory": target_inventory,

        "inventory_position": inventory_position,

        "replenishment_qty": replenishment_qty
    }


# =========================================================
# 8. Product lifecycle decision
# =========================================================

def decide_action(
    is_old_generation,
    current_status,
    phaseout_months,
    demand_ratio,
    has_sufficient_history,
    successor_launched,
    params=DEFAULT_PARAMS
):

    # Discontinuation is irreversible.

    if current_status == "DISCONTINUED":
        return "DISCONTINUE"

    # Newer products remain active.
    # Older products cannot exit before their
    # successor has been launched.

    if (
        not is_old_generation
        or not successor_launched
        or not has_sufficient_history
    ):
        return "CONTINUE"

    # Severe demand decline after a minimum
    # phase-out period.

    if (
        current_status == "PHASE_OUT"

        and phaseout_months
        >= params.minimum_phaseout_months

        and demand_ratio
        <= params.discontinue_threshold
    ):

        return "DISCONTINUE"

    # Phase-out means no new replenishment,
    # but existing inventory can still be sold.

    if demand_ratio <= params.phaseout_threshold:

        return "PHASE_OUT"

    # A phase-out product may return to active
    # status if demand recovers.

    return "CONTINUE"


# =========================================================
# 9. Complete inventory decision function
# =========================================================

def make_inventory_decision(
    model,
    demand_history,
    on_hand_inventory,
    outstanding_orders,
    lead_time,
    is_old_generation,
    successor_launched,
    current_status,
    phaseout_months,
    features,
    params=DEFAULT_PARAMS
):

    if model not in MODELS:

        raise ValueError(
            f"Unknown model: {model}"
        )

    # Step 1: Traditional demand forecast.

    base_forecast = forecast_demand(
        demand_history,
        params
    )

    # Step 2: Extract model-specific risk inputs.

    cannibalisation, obsolescence = (
        get_external_risks(
            model,
            features
        )
    )

    # Step 3: Adjust expected demand.

    adjusted_forecast, combined_risk = (
        adjust_demand(
            base_forecast,
            cannibalisation,
            obsolescence,
            params
        )
    )

    # Step 4: Compare current expected demand
    # against early lifecycle demand.

    reference_demand = (
        calculate_reference_demand(
            demand_history,
            params
        )
    )

    if reference_demand > 0:

        demand_ratio = (
            adjusted_forecast
            / reference_demand
        )

    else:

        # Avoid triggering discontinuation
        # without a meaningful reference level.

        demand_ratio = 1.0

    has_sufficient_history = (
        len(demand_history)
        >= params.reference_window

        and reference_demand > 0
    )

    # Step 5: Lifecycle decision.

    action = decide_action(
        is_old_generation=is_old_generation,

        current_status=current_status,

        phaseout_months=phaseout_months,

        demand_ratio=demand_ratio,

        has_sufficient_history=(
            has_sufficient_history
        ),

        successor_launched=successor_launched,

        params=params
    )

    # Step 6: Replenishment decision.

    replenishment = calculate_replenishment(
        adjusted_forecast=adjusted_forecast,

        on_hand_inventory=on_hand_inventory,

        outstanding_orders=outstanding_orders,

        lead_time=lead_time,

        params=params
    )

    if action != "CONTINUE":

        replenishment["replenishment_qty"] = 0

    # Step 7: Update lifecycle status.

    if action == "DISCONTINUE":

        next_status = "DISCONTINUED"

        next_phaseout_months = phaseout_months

    elif action == "PHASE_OUT":

        next_status = "PHASE_OUT"

        next_phaseout_months = (
            phaseout_months + 1
        )

    else:

        next_status = "ACTIVE"

        next_phaseout_months = 0

    # Step 8: Return all decision information.

    return {
        "model": model,

        "action": action,

        "next_status": next_status,

        "next_phaseout_months": (
            next_phaseout_months
        ),

        "base_demand_forecast": base_forecast,

        "adjusted_demand_forecast": (
            adjusted_forecast
        ),

        "reference_demand": reference_demand,

        "demand_ratio": demand_ratio,

        "cannibalisation_risk": cannibalisation,

        "obsolescence_risk": obsolescence,

        "combined_lifecycle_risk": combined_risk,

        **replenishment
    }


# =========================================================
# 10. Prototype decision test
# =========================================================

def test_inventory_decision():

    # Illustrative older-generation SKU.
    # These are test values, not experimental results.

    demand_history = [
        120, 115, 125,
        118, 122, 120,
        95, 85, 70,
        60, 55, 50
    ]

    features = {
        "rag_cannibalisation_risk": 0.50,

        "rag_obsolescence_risk": 0.25,

        "kg_cannibalisation_risk": 0.75,

        "kg_obsolescence_risk": 0.50
    }

    results = []

    for model in MODELS:

        decision = make_inventory_decision(
            model=model,

            demand_history=demand_history,

            on_hand_inventory=80,

            outstanding_orders=0,

            lead_time=1,

            is_old_generation=True,

            successor_launched=True,

            current_status="ACTIVE",

            phaseout_months=0,

            features=features
        )

        results.append(decision)

    results_df = pd.DataFrame(results)

    columns = [
        "model",
        "base_demand_forecast",
        "adjusted_demand_forecast",
        "combined_lifecycle_risk",
        "demand_ratio",
        "action",
        "replenishment_qty"
    ]

    print("\n========== DECISION TEST ==========")

    print(
        results_df[columns]
        .round(4)
        .to_string(index=False)
    )

    # Test the replenishment function separately.

    order_test = calculate_replenishment(
        adjusted_forecast=100,
        on_hand_inventory=80,
        outstanding_orders=20,
        lead_time=1
    )

    assert order_test["replenishment_qty"] == 150

    # Test phase-out and discontinuation rules.

    assert decide_action(
        True, "ACTIVE", 0, 0.40, True, True
    ) == "PHASE_OUT"

    assert decide_action(
        True, "PHASE_OUT", 2, 0.15, True, True
    ) == "DISCONTINUE"

    assert decide_action(
        True, "DISCONTINUED", 2, 0.90, True, True
    ) == "DISCONTINUE"

    assert decide_action(
        False, "ACTIVE", 0, 0.10, True, True
    ) == "CONTINUE"

    assert decide_action(
        True, "ACTIVE", 0, 0.10, True, False
    ) == "CONTINUE"

    assert decide_action(
        True, "PHASE_OUT", 1, 0.80, True, True
    ) == "CONTINUE"

    assert safe_risk(float("nan")) == 0.0

    print("\nDecision logic checks: PASSED")

    print(
        "Inventory decision prototype completed."
    )


if __name__ == "__main__":

    test_inventory_decision()
