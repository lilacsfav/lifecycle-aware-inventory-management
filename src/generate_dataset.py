import os
import numpy as np
import pandas as pd

# Reproducible synthetic electronics inventory dataset.
# Fixed random seed means the same dataset is generated each time.
rng = np.random.default_rng(42)

families = [
    {"family": "Smartphone A", "old": "A24", "new": "A25", "category": "Smartphone",
     "old_base_demand": 120, "new_base_demand": 145, "old_price": 650, "new_price": 780,
     "old_cost": 430, "new_cost": 520, "lead_time": 1, "holding_rate": 0.02},
    {"family": "Tablet B", "old": "B24", "new": "B25", "category": "Tablet",
     "old_base_demand": 75, "new_base_demand": 92, "old_price": 420, "new_price": 510,
     "old_cost": 275, "new_cost": 340, "lead_time": 1, "holding_rate": 0.025},
    {"family": "Laptop C", "old": "C24", "new": "C25", "category": "Laptop",
     "old_base_demand": 42, "new_base_demand": 55, "old_price": 1050, "new_price": 1250,
     "old_cost": 730, "new_cost": 870, "lead_time": 1, "holding_rate": 0.018},
    {"family": "Smartwatch D", "old": "D24", "new": "D25", "category": "Smartwatch",
     "old_base_demand": 95, "new_base_demand": 118, "old_price": 230, "new_price": 290,
     "old_cost": 135, "new_cost": 175, "lead_time": 1, "holding_rate": 0.03},
]

sku_rows = []
for f in families:
    for kind in ["old", "new"]:
        sku = f[kind]
        sku_rows.append({
            "sku_id": sku,
            "product_family": f["family"],
            "category": f["category"],
            "generation": "2024" if kind == "old" else "2025",
            "launch_date": "2023-01-01" if kind == "old" else "2024-01-01",
            "unit_cost": f[f"{kind}_cost"],
            "selling_price": f[f"{kind}_price"],
            "lead_time_months": f["lead_time"],
            "monthly_holding_cost_per_unit": round(f[f"{kind}_cost"] * f["holding_rate"], 2),
            "old_sku_id": f["old"] if kind == "new" else "",
            "new_sku_id": f["new"] if kind == "old" else "",
            "base_monthly_demand_simulation_parameter": f[f"{kind}_base_demand"]
        })

sku_master = pd.DataFrame(sku_rows)

months = pd.date_range("2023-01-01", periods=36, freq="MS")
seasonality = {1: .94, 2: .92, 3: .98, 4: .99, 5: 1.00, 6: 1.02,
               7: 1.00, 8: 1.01, 9: 1.03, 10: 1.05, 11: 1.15, 12: 1.20}
rows = []

for f in families:
    for kind in ["old", "new"]:
        sku = f[kind]
        base = f[f"{kind}_base_demand"]
        launch_idx = 0 if kind == "old" else 12
        ending_inventory = int(round(base * 1.15)) if kind == "old" else 0
        order_due = 0

        for t, month in enumerate(months):
            age = t - launch_idx
            if kind == "new" and t < launch_idx:
                demand, cannibal, obsolete, ramp = 0, 0.0, 1.0, 0.0
            else:
                ramp = 1.0 if kind == "old" else min(1.0, (age + 1) / 4)
                obsolete = float(np.exp(-.008 * max(age, 0))) if kind == "old" else 1.0
                cannibal = min(.30, .30 * (1 - np.exp(-.18 * max(t - 12, 0)))) if kind == "old" and t >= 12 else 0.0
                if kind == "old":
                    expected = base * seasonality[month.month] * obsolete * (1 - cannibal)
                else:
                    expected = base * seasonality[month.month] * ramp
                demand = max(0, int(round(expected * max(.70, rng.normal(1.0, .08)))))

            receipts = order_due
            beginning = ending_inventory + receipts
            sales = min(demand, beginning)
            stockout = demand - sales
            ending_inventory = beginning - sales
            target = int(round(base * 1.5)) if (kind == "old" or t >= launch_idx) else 0
            replenishment = max(0, target - ending_inventory) if (kind == "old" or t >= launch_idx) else 0

            rows.append({
                "month": month.strftime("%Y-%m"), "sku_id": sku,
                "demand": int(demand), "sales": int(sales),
                "beginning_inventory": int(beginning), "receipts": int(receipts),
                "ending_inventory": int(ending_inventory), "stockout_units": int(stockout),
                "replenishment_qty": int(replenishment),
                "on_order_end_of_month": int(replenishment),
                "selling_price": f[f"{kind}_price"], "unit_cost": f[f"{kind}_cost"],
                "sim_cannibalisation_rate": round(cannibal, 4),
                "sim_obsolescence_factor": round(obsolete, 4),
                "sim_launch_ramp": round(ramp, 4)
            })
            order_due = replenishment

monthly_inventory = pd.DataFrame(rows)
os.makedirs("electronics_inventory_dataset", exist_ok=True)
sku_master.to_csv("electronics_inventory_dataset/sku_master.csv", index=False)
monthly_inventory.to_csv("electronics_inventory_dataset/monthly_inventory.csv", index=False)
print("Created 8 SKUs and", len(monthly_inventory), "monthly records.")
