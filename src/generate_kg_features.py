
from pathlib import Path
import json
import re

import pandas as pd
import networkx as nx

from knowledge_graph import (
    add_product_nodes,
    add_document_nodes,
    add_signal_nodes,
    get_lifecycle_features,
    temporal_snapshot,
    validate_snapshot,
    print_graph_summary,
    export_graph,
    parse_strength
)


# =========================================================
# 1. Configuration
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(exist_ok=True)

SIGNAL_TYPES = [
    "cannibalisation",
    "obsolescence"
]

INVENTORY_FILE = DATA / "monthly_inventory.csv"
SKU_FILE = DATA / "sku_master.csv"
DOCUMENT_FILE = DATA / "external_documents.csv"

SIGNAL_FILE = OUTPUTS / "all_extracted_signals.csv"

RAG_FEATURE_FILE = OUTPUTS / "monthly_rag_features.csv"
KG_FEATURE_FILE = OUTPUTS / "monthly_kg_features.csv"

INTEGRATED_FILE = (
    OUTPUTS / "integrated_inventory_data.csv"
)


# =========================================================
# 2. Helper functions
# =========================================================

def to_bool(series):

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "1.0"])
    )


def to_date(series):

    return pd.to_datetime(
        series,
        errors="raise"
    ).dt.strftime("%Y-%m-%d")


def risk_score(strengths, detected):

    if not detected:
        return 0.0

    valid = [
        value for value in strengths
        if value is not None and pd.notna(value)
    ]

    # Unknown strength is not equivalent to zero risk.
    return max(valid) if valid else None


# =========================================================
# 3. Load input datasets
# =========================================================

def load_data():

    inventory = pd.read_csv(INVENTORY_FILE)

    sku_master = pd.read_csv(SKU_FILE)

    documents = pd.read_csv(DOCUMENT_FILE)

    signals = pd.read_csv(SIGNAL_FILE)

    inventory["sku_id"] = (
        inventory["sku_id"].astype(str).str.strip()
    )

    inventory["as_of_date"] = (
        pd.to_datetime(inventory["month"])
        + pd.offsets.MonthEnd(0)
    ).dt.strftime("%Y-%m-%d")

    signals["decision_date"] = to_date(
        signals["decision_date"]
    )

    signals["publication_date"] = to_date(
        signals["publication_date"]
    )

    documents["publication_date"] = to_date(
        documents["publication_date"]
    )

    signals["target_sku"] = (
        signals["target_sku"].astype(str).str.strip()
    )

    signals["document_id"] = (
        signals["document_id"].astype(str).str.strip()
    )

    documents["document_id"] = (
        documents["document_id"].astype(str).str.strip()
    )

    # Validate unique inventory observations.

    assert not inventory.duplicated(
        ["sku_id", "as_of_date"]
    ).any(), "Duplicate inventory observations"

    assert not documents["document_id"].duplicated().any(), (
        "Duplicate document IDs"
    )

    assert not signals.duplicated(
        ["target_sku", "decision_date", "document_id"]
    ).any(), "Duplicate extraction rows"

    # Check temporal validity.

    assert (
        signals["publication_date"]
        <= signals["decision_date"]
    ).all(), "Future documents detected"

    # Check source publication dates against original data.

    publication_map = documents.set_index(
        "document_id"
    )["publication_date"]

    original_dates = signals["document_id"].map(
        publication_map
    )

    assert original_dates.notna().all(), (
        "Unknown document IDs"
    )

    assert (
        original_dates == signals["publication_date"]
    ).all(), "Publication date mismatch"

    print("\n========== INPUT DATA ==========")

    print("Inventory observations:", len(inventory))
    print("SKUs:", inventory["sku_id"].nunique())
    print("Months:", inventory["month"].nunique())
    print("External documents:", len(documents))
    print("Extraction rows:", len(signals))

    return inventory, sku_master, documents, signals


# =========================================================
# 4. Filter verified negative lifecycle signals
# =========================================================

def filter_risk_signals(signals, documents):

    usable = (
        to_bool(signals["usable_for_risk"])
        & to_bool(signals["valid_document_id"])
        & to_bool(signals["evidence_verified"])
        & (
            signals["affected_sku"]
            == signals["target_sku"]
        )
        & signals["signal_type"].isin(SIGNAL_TYPES)
        & (
            signals["impact_direction"] == "negative"
        )
    )

    risk_signals = signals.loc[usable].copy()

    # Recheck evidence using original document content.

    content_map = documents.set_index(
        "document_id"
    )["content"].fillna("").to_dict()

    evidence_checks = []

    for _, row in risk_signals.iterrows():

        evidence = (
            ""
            if pd.isna(row["evidence"])
            else str(row["evidence"]).strip()
        )

        content = str(
            content_map.get(row["document_id"], "")
        )

        evidence_checks.append(
            bool(evidence) and evidence in content
        )

    assert all(evidence_checks), (
        "Evidence verification failed"
    )

    risk_signals["risk_score"] = (
        risk_signals["signal_strength"].apply(
            parse_strength
        )
    )

    print("\n========== RISK FILTER ==========")

    print("All extraction rows:", len(signals))

    print(
        "Usable risk rows:",
        len(risk_signals)
    )

    print(
        "Excluded rows:",
        len(signals) - len(risk_signals)
    )

    return risk_signals


# =========================================================
# 5. Build full temporal Knowledge Graph
# =========================================================

def build_full_graph(
    sku_master,
    documents,
    risk_signals
):

    graph = nx.MultiDiGraph()

    # Reuse the existing graph functions.

    add_product_nodes(
        graph,
        sku_master
    )

    document_lookup = add_document_nodes(
        graph,
        documents
    )

    # Match the original RAG retrieval logic:
    # SKU mentions may appear in title or content.

    for _, row in documents.iterrows():

        doc_id = row["document_id"]

        title = (
            ""
            if pd.isna(row["title"])
            else str(row["title"])
        )

        content = (
            ""
            if pd.isna(row["content"])
            else str(row["content"])
        )

        combined_text = title + ". " + content

        for node, attrs in list(
            graph.nodes(data=True)
        ):

            if attrs["node_type"] != "sku":
                continue

            sku = attrs["sku"]

            pattern = rf"\b{re.escape(sku)}\b"

            if re.search(
                pattern,
                combined_text,
                flags=re.IGNORECASE
            ):

                graph.add_edge(
                    f"DOC:{doc_id}",
                    node,
                    key="MENTIONS",
                    relation="MENTIONS",
                    publication_date=(
                        row["publication_date"]
                    )
                )

    # Keep the earliest retrieval date of each
    # unique SKU-document-signal combination.
    #
    # Later cached appearances are not new evidence.

    unique_signals = (
        risk_signals
        .sort_values("decision_date")
        .drop_duplicates(
            subset=[
                "target_sku",
                "document_id",
                "signal_type"
            ],
            keep="first"
        )
        .copy()
    )

    print(
        "\nUnique historical risk evidence:",
        len(unique_signals)
    )

    add_signal_nodes(
        graph,
        unique_signals,
        document_lookup
    )

    # Confirm that all eligible unique risk records
    # were incorporated into the graph.

    support_count = sum(
        attrs["relation"] == "SUPPORTED_BY"
        for _, _, attrs in graph.edges(data=True)
    )

    assert support_count == len(unique_signals), (
        "Some eligible risk evidence was not added "
        "to the Knowledge Graph."
    )

    print_graph_summary(graph)

    export_graph(
        graph,
        "full_knowledge_graph.graphml"
    )

    return graph


# =========================================================
# 6. Generate current RAG-LLM features
# =========================================================

def generate_rag_features(
    inventory,
    signals,
    risk_signals
):

    results = []

    for _, row in inventory.iterrows():

        sku = row["sku_id"]
        date = row["as_of_date"]

        current_retrieval = signals[
            (signals["target_sku"] == sku)
            & (signals["decision_date"] == date)
        ]

        current_risks = risk_signals[
            (risk_signals["target_sku"] == sku)
            & (risk_signals["decision_date"] == date)
        ]

        features = {
            "sku_id": sku,
            "as_of_date": date,

            "rag_retrieved_document_count":
                current_retrieval[
                    "document_id"
                ].nunique()
        }

        for signal_type in SIGNAL_TYPES:

            selected = current_risks[
                current_risks["signal_type"]
                == signal_type
            ]

            doc_ids = sorted(
                selected["document_id"]
                .unique()
                .tolist()
            )

            detected = bool(doc_ids)

            strengths = (
                selected["risk_score"].tolist()
            )

            prefix = f"rag_{signal_type}"

            features[f"{prefix}_risk"] = risk_score(
                strengths,
                detected
            )

            features[f"{prefix}_detected"] = int(
                detected
            )

            features[f"{prefix}_document_count"] = len(
                doc_ids
            )

            features[f"{prefix}_document_ids"] = (
                json.dumps(doc_ids)
            )

        results.append(features)

    return pd.DataFrame(results)


# =========================================================
# 7. Generate historical KG features
# =========================================================

def generate_kg_features(inventory, graph):

    results = []

    # Validate each monthly graph snapshot once.

    for date in sorted(
        inventory["as_of_date"].unique()
    ):

        snapshot = temporal_snapshot(
            graph,
            date
        )

        validate_snapshot(
            snapshot,
            date
        )

    for _, row in inventory.iterrows():

        sku = row["sku_id"]
        date = row["as_of_date"]

        original = get_lifecycle_features(
            graph,
            sku,
            date
        )

        features = {
            "sku_id": sku,
            "as_of_date": date
        }

        for signal_type in SIGNAL_TYPES:

            prefix = f"kg_{signal_type}"

            detected = original[
                f"{signal_type}_detected"
            ]

            risk = original[
                f"{signal_type}_risk"
            ]

            # No evidence = no detected risk.
            # Evidence with unknown strength = missing.

            if detected == 0:
                risk = 0.0

            features[f"{prefix}_risk"] = risk

            features[f"{prefix}_detected"] = detected

            features[f"{prefix}_document_count"] = (
                original[
                    f"{signal_type}_document_count"
                ]
            )

            features[f"{prefix}_document_ids"] = (
                original[
                    f"{signal_type}_document_ids"
                ]
            )

        results.append(features)

    return pd.DataFrame(results)


# =========================================================
# 8. Merge structured data and external features
# =========================================================

def integrate_data(
    inventory,
    rag_features,
    kg_features
):

    # Exclude synthetic ground-truth mechanisms.

    simulation_columns = [
        col for col in inventory.columns
        if col.startswith("sim_")
    ]

    structured = inventory.drop(
        columns=simulation_columns
    ).copy()

    # Clearly identify historical policy variables.

    structured = structured.rename(
        columns={
            "replenishment_qty":
                "historical_replenishment_qty",

            "on_order_end_of_month":
                "historical_on_order_end_of_month"
        }
    )

    keys = [
        "sku_id",
        "as_of_date"
    ]

    integrated = structured.merge(
        rag_features,
        on=keys,
        how="left",
        validate="one_to_one"
    )

    integrated = integrated.merge(
        kg_features,
        on=keys,
        how="left",
        validate="one_to_one"
    )

    assert len(integrated) == len(inventory)

    assert not integrated.duplicated(keys).any()

    assert not any(
        col.startswith("sim_")
        for col in integrated.columns
    )

    # Historical KG should include current RAG
    # evidence as well as earlier retrieved evidence.

    for signal_type in SIGNAL_TYPES:

        rag_count = integrated[
            f"rag_{signal_type}_document_count"
        ]

        kg_count = integrated[
            f"kg_{signal_type}_document_count"
        ]

        assert (kg_count >= rag_count).all(), (
            f"Missing historical KG evidence: "
            f"{signal_type}"
        )

    integrated = integrated.sort_values(
        ["sku_id", "as_of_date"]
    ).reset_index(drop=True)

    return integrated


# =========================================================
# 9. Print feature summary
# =========================================================

def print_feature_summary(
    inventory,
    rag_features,
    kg_features,
    integrated
):

    print("\n========== FEATURE SUMMARY ==========")

    print("Inventory rows:", len(inventory))

    print("RAG feature rows:", len(rag_features))

    print("KG feature rows:", len(kg_features))

    print("Integrated rows:", len(integrated))

    print(
        "Integrated columns:",
        len(integrated.columns)
    )

    print(
        "\nSKU-months with no retrieved documents:",
        (
            integrated["rag_retrieved_document_count"]
            == 0
        ).sum()
    )

    for signal_type in SIGNAL_TYPES:

        print(f"\n--- {signal_type.upper()} ---")

        for method in ["rag", "kg"]:

            prefix = f"{method}_{signal_type}"

            detected = integrated[
                f"{prefix}_detected"
            ].sum()

            average_risk = integrated[
                f"{prefix}_risk"
            ].mean()

            unknown = integrated[
                f"{prefix}_risk"
            ].isna().sum()

            print(
                f"{method.upper()} detected months:",
                detected
            )

            print(
                f"{method.upper()} average risk:",
                round(average_risk, 4)
            )

            print(
                f"{method.upper()} unknown strengths:",
                unknown
            )

        rag_risk = integrated[
            f"rag_{signal_type}_risk"
        ]

        kg_risk = integrated[
            f"kg_{signal_type}_risk"
        ]

        print(
            "Months where KG risk exceeds RAG risk:",
            (kg_risk > rag_risk).sum()
        )

    # Show example lifecycle features for A24.

    example = integrated[
        (integrated["sku_id"] == "A24")
        & (
            integrated["month"].isin([
                "2024-06",
                "2024-07",
                "2024-08"
            ])
        )
    ]

    example_columns = [
        "sku_id",
        "month",
        "rag_cannibalisation_risk",
        "kg_cannibalisation_risk",
        "rag_obsolescence_risk",
        "kg_obsolescence_risk"
    ]

    print("\n========== A24 EXAMPLE ==========")

    print(
        example[example_columns].to_string(
            index=False
        )
    )


# =========================================================
# 10. Main execution
# =========================================================

def main():

    inventory, sku_master, documents, signals = (
        load_data()
    )

    risk_signals = filter_risk_signals(
        signals,
        documents
    )

    graph = build_full_graph(
        sku_master,
        documents,
        risk_signals
    )

    rag_features = generate_rag_features(
        inventory,
        signals,
        risk_signals
    )

    kg_features = generate_kg_features(
        inventory,
        graph
    )

    integrated = integrate_data(
        inventory,
        rag_features,
        kg_features
    )

    rag_features.to_csv(
        RAG_FEATURE_FILE,
        index=False
    )

    kg_features.to_csv(
        KG_FEATURE_FILE,
        index=False
    )

    integrated.to_csv(
        INTEGRATED_FILE,
        index=False
    )

    print_feature_summary(
        inventory,
        rag_features,
        kg_features,
        integrated
    )

    print("\n========== OUTPUT FILES ==========")

    print(RAG_FEATURE_FILE)
    print(KG_FEATURE_FILE)
    print(INTEGRATED_FILE)

    print(
        "\nMonthly feature generation completed."
    )


if __name__ == "__main__":

    main()
