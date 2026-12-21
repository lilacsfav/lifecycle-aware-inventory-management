
from pathlib import Path
import re
import json

import pandas as pd
import networkx as nx


# =========================================================
# 1. File paths and configuration
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(exist_ok=True)

SKU_FILE = DATA / "sku_master.csv"
DOCUMENT_FILE = DATA / "external_documents.csv"
SIGNAL_FILE = OUTPUTS / "test_extracted_signals.csv"

TEST_SKU = "A24"
TEST_DATE = "2024-06-30"

SIGNAL_TYPES = {
    "cannibalisation",
    "obsolescence"
}


# =========================================================
# 2. Helper functions
# =========================================================

def find_column(df, candidates, required=True):
    """Find a column using alternative names."""

    lookup = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    if required:
        raise ValueError(
            f"Expected one of: {candidates}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def normalise_signal(value):
    """Standardise lifecycle signal names."""

    value = str(value).strip().lower()
    value = value.replace("cannibalization", "cannibalisation")

    return value


def normalise_text(value):
    """Normalise whitespace for evidence verification."""

    return " ".join(str(value).split()).casefold()


def normalise_date(value):
    """Convert a date to a standard ISO string."""

    return pd.to_datetime(value, errors="raise").strftime(
        "%Y-%m-%d"
    )


def parse_strength(value):
    """Convert signal strength to a prototype risk score."""

    if pd.isna(value):
        return None

    mapping = {
        "none": 0.0,
        "low": 0.25,
        "weak": 0.25,
        "medium": 0.5,
        "moderate": 0.5,
        "high": 0.75,
        "strong": 0.75,
        "very high": 1.0
    }

    text = str(value).strip().lower()

    if text in mapping:
        return mapping[text]

    try:
        score = float(value)

        if 0 <= score <= 1:
            return score

    except ValueError:
        pass

    return None


# =========================================================
# 3. Build product relationships
# =========================================================

def add_product_nodes(graph, sku_df):

    sku_col = find_column(
        sku_df, ["sku", "sku_id", "product_id"]
    )

    family_col = find_column(
        sku_df, ["family", "product_family", "family_id"]
    )

    generation_col = find_column(
        sku_df,
        ["generation", "version", "product_generation",
         "generation_type", "product_version"],
        required=False
    )

    launch_col = find_column(
        sku_df,
        ["launch_date", "release_date", "launch_month"],
        required=False
    )

    sku_df = sku_df.copy()

    sku_df[sku_col] = (
        sku_df[sku_col].astype(str).str.strip()
    )

    if sku_df[sku_col].duplicated().any():
        raise ValueError("Duplicate SKU IDs in sku_master.csv")

    for _, row in sku_df.iterrows():

        sku = str(row[sku_col])
        family = str(row[family_col])

        sku_node = f"SKU:{sku}"
        family_node = f"FAMILY:{family}"

        attributes = {
            "node_type": "sku",
            "sku": sku,
            "family": family
        }

        if generation_col:
            attributes["generation"] = str(
                row[generation_col]
            )

        if launch_col and pd.notna(row[launch_col]):
            attributes["launch_date"] = normalise_date(
                row[launch_col]
            )

        graph.add_node(sku_node, **attributes)

        graph.add_node(
            family_node,
            node_type="product_family",
            name=family
        )

        graph.add_edge(
            sku_node,
            family_node,
            key="BELONGS_TO",
            relation="BELONGS_TO"
        )

    # Identify old/new generation relationships.

    for family, group in sku_df.groupby(family_col):

        if len(group) != 2:
            print(
                f"Warning: {family} does not contain "
                "exactly two SKUs."
            )
            continue

        old_sku = None
        new_sku = None

        if generation_col:

            for _, row in group.iterrows():

                generation = str(
                    row[generation_col]
                ).strip().lower()

                if generation in {
                    "old", "older", "previous",
                    "old_generation"
                }:
                    old_sku = str(row[sku_col])

                elif generation in {
                    "new", "newer", "current",
                    "new_generation"
                }:
                    new_sku = str(row[sku_col])

        # Fallback: use distinct product launch dates.

        if not old_sku or not new_sku:

            if launch_col:

                ordered = group.copy()

                ordered["_launch"] = pd.to_datetime(
                    ordered[launch_col],
                    errors="coerce"
                )

                if (
                    ordered["_launch"].notna().all()
                    and ordered["_launch"].nunique() == 2
                ):
                    ordered = ordered.sort_values("_launch")

                    old_sku = str(
                        ordered.iloc[0][sku_col]
                    )

                    new_sku = str(
                        ordered.iloc[1][sku_col]
                    )

        if old_sku and new_sku:

            attributes = {
                "relation": "SUCCESSOR_OF"
            }

            launch_date = graph.nodes[
                f"SKU:{new_sku}"
            ].get("launch_date")

            if launch_date:
                attributes["available_from"] = launch_date

            graph.add_edge(
                f"SKU:{new_sku}",
                f"SKU:{old_sku}",
                key="SUCCESSOR_OF",
                **attributes
            )

        else:
            print(
                f"Warning: Cannot identify old/new "
                f"generations for {family}."
            )


# =========================================================
# 4. Add documents and preserve publication dates
# =========================================================

def add_document_nodes(graph, documents_df):

    id_col = find_column(
        documents_df,
        ["document_id", "doc_id", "id"]
    )

    date_col = find_column(
        documents_df,
        ["publication_date", "published_date",
         "publish_date", "published_at", "date"]
    )

    text_col = find_column(
        documents_df,
        ["text", "content", "document_text",
         "body", "article_text", "document"]
    )

    title_col = find_column(
        documents_df,
        ["title", "headline"],
        required=False
    )

    source_col = find_column(
        documents_df,
        ["source", "source_name", "document_type"],
        required=False
    )

    documents = {}

    for _, row in documents_df.iterrows():

        doc_id = str(row[id_col]).strip()

        if doc_id in documents:
            raise ValueError(f"Duplicate document ID: {doc_id}")

        publication_date = normalise_date(row[date_col])
        document_text = str(row[text_col])

        doc_node = f"DOC:{doc_id}"

        attributes = {
            "node_type": "document",
            "document_id": doc_id,
            "publication_date": publication_date,
            "text": document_text
        }

        if title_col:
            attributes["title"] = str(row[title_col])

        if source_col:
            attributes["source"] = str(row[source_col])

        graph.add_node(doc_node, **attributes)

        documents[doc_id] = attributes

        # Exact SKU mention matching.

        for node, data in list(graph.nodes(data=True)):

            if data["node_type"] != "sku":
                continue

            sku = data["sku"]

            pattern = (
                r"(?<![A-Za-z0-9])"
                + re.escape(sku)
                + r"(?![A-Za-z0-9])"
            )

            if re.search(
                pattern,
                document_text,
                flags=re.IGNORECASE
            ):

                graph.add_edge(
                    doc_node,
                    node,
                    key="MENTIONS",
                    relation="MENTIONS",
                    publication_date=publication_date
                )

    return documents


# =========================================================
# 5. Add verified lifecycle signals
# =========================================================

def add_signal_nodes(graph, signals_df, documents):

    sku_col = find_column(
        signals_df,
        ["sku", "sku_id", "target_sku", "affected_sku"]
    )

    signal_col = find_column(
        signals_df,
        ["signal_type", "signal", "lifecycle_signal",
         "risk_type"]
    )

    doc_col = find_column(
        signals_df,
        ["document_id", "doc_id", "source_document_id"]
    )

    evidence_col = find_column(
        signals_df,
        ["evidence", "evidence_quote", "evidence_text",
         "supporting_evidence"]
    )

    strength_col = find_column(
        signals_df,
        ["strength", "signal_strength", "severity",
         "intensity", "risk_level", "score"],
        required=False
    )

    query_date_col = find_column(
        signals_df,
        ["as_of_date", "query_date", "decision_date",
         "cutoff_date"],
        required=False
    )

    accepted = 0
    rejected = 0

    for _, row in signals_df.iterrows():

        sku = str(row[sku_col]).strip()
        signal = normalise_signal(row[signal_col])
        doc_id = str(row[doc_col]).strip()

        evidence = (
            ""
            if pd.isna(row[evidence_col])
            else str(row[evidence_col]).strip()
        )

        sku_node = f"SKU:{sku}"
        doc_node = f"DOC:{doc_id}"

        # Reject unsupported signal categories.

        if signal not in SIGNAL_TYPES:
            rejected += 1
            continue

        # Validate SKU and document IDs.

        if sku_node not in graph or doc_id not in documents:
            rejected += 1
            continue

        document = documents[doc_id]

        publication_date = document["publication_date"]

        # Check temporal validity.

        query_date = (
            normalise_date(row[query_date_col])
            if query_date_col
            else TEST_DATE
        )

        if publication_date > query_date:
            rejected += 1
            continue

        # Verify target SKU relevance.

        if not graph.has_edge(
            doc_node, sku_node, key="MENTIONS"
        ):
            rejected += 1
            continue

        # Verify supporting evidence against original text.

        if (
            not evidence
            or normalise_text(evidence)
            not in normalise_text(document["text"])
        ):
            rejected += 1
            continue

        # One signal concept per SKU and signal type.
        # Repeated reports attach to the same concept.

        signal_node = f"SIGNAL:{sku}:{signal}"

        graph.add_node(
            signal_node,
            node_type="lifecycle_signal",
            sku=sku,
            signal_type=signal
        )

        graph.add_edge(
            sku_node,
            signal_node,
            key="AFFECTED_BY",
            relation="AFFECTED_BY"
        )

        # Keep extraction date separate from publication date.

        edge_key = f"SUPPORTED_BY:{query_date}"

        attributes = {
            "relation": "SUPPORTED_BY",
            "publication_date": publication_date,
            "as_of_date": query_date,
            "evidence": evidence
        }

        if strength_col:

            strength = parse_strength(row[strength_col])

            if strength is not None:
                attributes["strength"] = strength

        # Avoid duplicate evidence from the same document
        # for the same extraction date.

        if graph.has_edge(
            signal_node, doc_node, key=edge_key
        ):
            continue

        graph.add_edge(
            signal_node,
            doc_node,
            key=edge_key,
            **attributes
        )

        accepted += 1

    print(f"Accepted evidence records: {accepted}")
    print(f"Rejected evidence records: {rejected}")


# =========================================================
# 6. Construct the complete Knowledge Graph
# =========================================================

def build_knowledge_graph():

    sku_df = pd.read_csv(SKU_FILE)
    documents_df = pd.read_csv(DOCUMENT_FILE)
    signals_df = pd.read_csv(SIGNAL_FILE)

    graph = nx.MultiDiGraph()

    add_product_nodes(graph, sku_df)

    documents = add_document_nodes(
        graph, documents_df
    )

    add_signal_nodes(
        graph, signals_df, documents
    )

    return graph


# =========================================================
# 7. Create a temporally valid graph snapshot
# =========================================================

def temporal_snapshot(graph, as_of_date):

    cutoff = normalise_date(as_of_date)

    snapshot = graph.copy()

    for node, data in list(snapshot.nodes(data=True)):

        if data["node_type"] == "document":

            if data["publication_date"] > cutoff:
                snapshot.remove_node(node)

    for source, target, key, data in list(
        snapshot.edges(keys=True, data=True)
    ):

        publication_date = data.get("publication_date")
        available_from = data.get("available_from")
        extraction_date = data.get("as_of_date")

        if any(
            date is not None and date > cutoff
            for date in [
                publication_date,
                available_from,
                extraction_date
            ]
        ):

            snapshot.remove_edge(source, target, key)

    # Hide unsupported lifecycle signals.

    for node, data in list(snapshot.nodes(data=True)):

        if data["node_type"] == "lifecycle_signal":

            has_support = any(
                edge_data["relation"] == "SUPPORTED_BY"
                for _, _, edge_data in
                snapshot.out_edges(node, data=True)
            )

            if not has_support:
                snapshot.remove_node(node)

    return snapshot


# =========================================================
# 8. Generate lifecycle features for inventory decisions
# =========================================================

def get_lifecycle_features(graph, sku, as_of_date):

    snapshot = temporal_snapshot(graph, as_of_date)

    sku_node = f"SKU:{sku}"

    if sku_node not in snapshot:
        raise ValueError(f"Unknown SKU: {sku}")

    features = {
        "sku": sku,
        "as_of_date": normalise_date(as_of_date)
    }

    for signal in sorted(SIGNAL_TYPES):

        signal_node = f"SIGNAL:{sku}:{signal}"

        document_ids = set()
        strengths = []

        if signal_node in snapshot:

            for _, doc_node, data in snapshot.out_edges(
                signal_node, data=True
            ):

                if data["relation"] != "SUPPORTED_BY":
                    continue

                document_ids.add(
                    snapshot.nodes[doc_node]["document_id"]
                )

                if "strength" in data:
                    strengths.append(data["strength"])

        # Use maximum strength rather than summing reports.
        # Repeated reports do not accumulate risk.

        risk = max(strengths) if strengths else None

        features[f"{signal}_risk"] = risk

        features[f"{signal}_detected"] = int(
            bool(document_ids)
        )

        features[f"{signal}_document_count"] = len(
            document_ids
        )

        features[f"{signal}_document_ids"] = json.dumps(
            sorted(document_ids)
        )

    return features


# =========================================================
# 9. Export graph and features
# =========================================================

def export_graph(graph, filename):

    path = OUTPUTS / filename

    nx.write_graphml(graph, path)

    print(f"Graph saved: {path}")


def print_graph_summary(graph):

    print("\n========== GRAPH SUMMARY ==========")
    print(f"Total nodes: {graph.number_of_nodes()}")
    print(f"Total edges: {graph.number_of_edges()}")

    node_types = {}

    for _, data in graph.nodes(data=True):

        node_type = data["node_type"]

        node_types[node_type] = (
            node_types.get(node_type, 0) + 1
        )

    print("\nNode types:")

    for name, count in sorted(node_types.items()):
        print(f"  {name}: {count}")

    edge_types = {}

    for _, _, data in graph.edges(data=True):

        relation = data["relation"]

        edge_types[relation] = (
            edge_types.get(relation, 0) + 1
        )

    print("\nRelationship types:")

    for name, count in sorted(edge_types.items()):
        print(f"  {name}: {count}")


# =========================================================
# 10. Temporal leakage checks
# =========================================================

def validate_snapshot(snapshot, as_of_date):

    cutoff = normalise_date(as_of_date)

    for _, data in snapshot.nodes(data=True):

        if data["node_type"] == "document":

            assert data["publication_date"] <= cutoff, (
                "Future document detected"
            )

    for _, _, data in snapshot.edges(data=True):

        for field in [
            "publication_date",
            "available_from",
            "as_of_date"
        ]:

            if field in data:

                assert data[field] <= cutoff, (
                    f"Future information detected: {field}"
                )

    print("Temporal leakage checks: PASSED")


# =========================================================
# 11. Main test
# =========================================================

if __name__ == "__main__":

    graph = build_knowledge_graph()

    print_graph_summary(graph)

    export_graph(
        graph,
        "knowledge_graph.graphml"
    )

    snapshot = temporal_snapshot(
        graph,
        TEST_DATE
    )

    validate_snapshot(
        snapshot,
        TEST_DATE
    )

    export_graph(
        snapshot,
        "knowledge_graph_2024-06-30.graphml"
    )

    features = get_lifecycle_features(
        graph,
        TEST_SKU,
        TEST_DATE
    )

    features_df = pd.DataFrame([features])

    features_df.to_csv(
        OUTPUTS / "test_kg_features.csv",
        index=False
    )

    print("\n========== LIFECYCLE FEATURES ==========")

    for key, value in features.items():
        print(f"{key}: {value}")

    print("\nKnowledge Graph test completed.")
