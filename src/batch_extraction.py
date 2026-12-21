
from pathlib import Path
import json
import time
import os

import pandas as pd

from rag_retrieval import retrieve_documents
from llm_extraction import extract_signals, SKUS, MODEL


# =========================================================
# 1. Configuration
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(exist_ok=True)

CACHE_FILE = OUTPUTS / "extraction_cache.json"

RESULT_FILE = OUTPUTS / "all_extracted_signals.csv"

RETRIEVAL_FILE = OUTPUTS / "batch_retrieval_log.csv"

PROGRESS_FILE = OUTPUTS / "batch_progress.json"

TOP_K = 5

START_DATE = "2023-01-01"
END_DATE = "2025-12-31"

# Start with a small test before running everything.
TEST_MODE = False

TEST_SKUS = ["A24"]

TEST_DATES = [
    "2024-06-30",
    "2024-07-31",
    "2024-08-31"
]

# Change this version if the extraction prompt changes.
CACHE_VERSION = f"v1:{MODEL}"



# =========================================================
# 2. Safe file saving
# =========================================================

def safe_replace(temp_path, path, max_attempts=10):

    for attempt in range(max_attempts):

        try:

            os.replace(temp_path, path)
            return

        except PermissionError:

            if attempt == max_attempts - 1:
                raise

            wait_time = min(
                0.5 * (attempt + 1), 5
            )

            print(
                f"File temporarily locked: {path.name}. "
                f"Retrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)


def save_json(data, path):

    temp_path = path.with_suffix(".tmp")

    with open(
        temp_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )

    safe_replace(temp_path, path)


def load_json(path, default):

    if not path.exists():
        return default

    with open(path, "r", encoding="utf-8") as file:

        return json.load(file)


def save_csv(df, path):

    temp_path = path.with_suffix(".tmp")

    df.to_csv(temp_path, index=False)

    safe_replace(temp_path, path)
    

# =========================================================
# 3. Load previous extraction cache
# =========================================================

def load_cache():

    cache = load_json(
        CACHE_FILE,
        {
            "version": CACHE_VERSION,
            "records": {}
        }
    )

    if cache["version"] != CACHE_VERSION:

        raise ValueError(
            "Cache version mismatch. "
            "Use a new cache file after changing "
            "the extraction model or prompt."
        )

    return cache


def cache_key(sku, document_id):

    return f"{sku}|{document_id}"


# =========================================================
# 4. Generate decision dates
# =========================================================

def generate_tasks():

    if TEST_MODE:

        skus = TEST_SKUS
        dates = TEST_DATES

    else:

        skus = SKUS

        dates = pd.date_range(
            start=START_DATE,
            end=END_DATE,
            freq=pd.offsets.MonthEnd()
        ).strftime("%Y-%m-%d").tolist()

    # Process chronologically.
    tasks = [
        (sku, date)
        for date in sorted(dates)
        for sku in skus
    ]

    return tasks


# =========================================================
# 5. Extract missing documents with retry
# =========================================================

def extract_with_retry(
    sku,
    decision_date,
    retrieved,
    max_attempts=3
):

    for attempt in range(max_attempts):

        try:

            return extract_signals(
                sku=sku,
                decision_date=decision_date,
                top_k=TOP_K,
                retrieved=retrieved
            )

        except Exception as error:

            print(
                f"Extraction attempt "
                f"{attempt + 1}/{max_attempts} failed:"
            )

            print(error)

            if attempt == max_attempts - 1:
                raise

            wait_time = 2 ** (attempt + 1)

            print(f"Retrying in {wait_time} seconds...")

            time.sleep(wait_time)


# =========================================================
# 6. Save extraction results
# =========================================================

def save_results(results):

    if not results:
        return

    df = pd.DataFrame(results)

    df = df.drop_duplicates(
        subset=[
            "target_sku",
            "decision_date",
            "document_id"
        ],
        keep="last"
    )

    df = df.sort_values(
        ["decision_date", "target_sku", "document_id"]
    )

    save_csv(df, RESULT_FILE)


def save_retrieval_log(records):

    if not records:
        return

    df = pd.DataFrame(records)

    df = df.drop_duplicates(
        subset=[
            "target_sku",
            "decision_date",
            "document_id"
        ],
        keep="last"
    )

    save_csv(df, RETRIEVAL_FILE)


# =========================================================
# 7. Main batch extraction
# =========================================================

def run_batch():

    cache = load_cache()

    progress = load_json(
        PROGRESS_FILE,
        {
            "completed_tasks": []
        }
    )

    completed_tasks = set(
        progress["completed_tasks"]
    )

    if RESULT_FILE.exists():

        all_results = pd.read_csv(
            RESULT_FILE
        ).to_dict("records")

    else:

        all_results = []

    if RETRIEVAL_FILE.exists():

        retrieval_records = pd.read_csv(
            RETRIEVAL_FILE
        ).to_dict("records")

    else:

        retrieval_records = []

    tasks = generate_tasks()

    api_calls = 0
    cache_hits = 0
    new_extractions = 0
    processed_tasks = 0

    print("\n========== BATCH EXTRACTION ==========")

    print("Test mode:", TEST_MODE)
    print("Total tasks:", len(tasks))
    print("Existing cache:", len(cache["records"]))

    for index, (sku, decision_date) in enumerate(
        tasks, start=1
    ):

        task_id = f"{sku}|{decision_date}"

        print(
            f"\n[{index}/{len(tasks)}] "
            f"{sku} | {decision_date}"
        )

        if task_id in completed_tasks:

            print("Already completed. Skipping.")
            continue

        query = (
            f"What external events indicate "
            f"cannibalisation or obsolescence "
            f"risk for product {sku}?"
        )

        # Retrieve top-k documents for this SKU-month.

        retrieved = retrieve_documents(
            query=query,
            decision_date=decision_date,
            top_k=TOP_K,
            sku=sku
        )

        if retrieved.empty:

            print("No eligible documents.")

            completed_tasks.add(task_id)

            save_json(
                {
                    "completed_tasks":
                        sorted(completed_tasks)
                },
                PROGRESS_FILE
            )

            processed_tasks += 1
            continue

        retrieved = retrieved.copy()

        retrieved["document_id"] = (
            retrieved["document_id"].astype(str)
        )

        # Identify documents that are not cached.

        missing_ids = []

        for doc_id in retrieved["document_id"]:

            key = cache_key(sku, doc_id)

            if key in cache["records"]:

                cache_hits += 1

            else:

                missing_ids.append(doc_id)

        missing_documents = retrieved[
            retrieved["document_id"].isin(
                missing_ids
            )
        ].copy()

        print("Retrieved:", len(retrieved))
        print("Cached:", len(retrieved) - len(missing_ids))
        print("New documents:", len(missing_ids))

        # Send only uncached documents to the LLM.

        if not missing_documents.empty:

            signals = extract_with_retry(
                sku=sku,
                decision_date=decision_date,
                retrieved=missing_documents
            )

            api_calls += 1

            for signal in signals:

                doc_id = signal["document_id"]

                key = cache_key(sku, doc_id)

                cached_signal = dict(signal)

                # Preserve the original extraction cutoff.

                cached_signal[
                    "first_extracted_for_date"
                ] = decision_date

                cache["records"][key] = cached_signal

                new_extractions += 1

            # Save immediately after successful extraction.

            save_json(cache, CACHE_FILE)

        # Reconstruct all results for this decision date,
        # including both cached and newly extracted records.

        for rank, (_, row) in enumerate(
            retrieved.iterrows(), start=1
        ):

            doc_id = row["document_id"]

            key = cache_key(sku, doc_id)

            signal = dict(cache["records"][key])

            publication_date = pd.Timestamp(
                row["publication_date"]
            ).strftime("%Y-%m-%d")

            if publication_date > decision_date:

                raise ValueError(
                    f"Future document detected: {doc_id}"
                )

            # The extraction itself is document-specific.
            # These fields describe its current retrieval.

            signal["target_sku"] = sku

            signal["decision_date"] = decision_date

            signal["publication_date"] = publication_date

            signal["similarity_score"] = float(
                row["similarity_score"]
            )

            signal["retrieval_rank"] = rank

            # Eligibility for downstream inventory risk.
            # Positive and neutral signals are retained
            # for evaluation but not treated as risks.

            signal["usable_for_risk"] = bool(
                signal["valid_document_id"]
                and signal["evidence_verified"]
                and signal["affected_sku"] == sku
                and signal["signal_type"] in {
                    "cannibalisation",
                    "obsolescence"
                }
                and signal["impact_direction"] == "negative"
            )

            all_results.append(signal)

            retrieval_records.append({
                "target_sku": sku,
                "decision_date": decision_date,
                "document_id": doc_id,
                "publication_date": publication_date,
                "similarity_score": float(
                    row["similarity_score"]
                ),
                "retrieval_rank": rank
            })

        # Save results before marking task complete.

        save_results(all_results)

        save_retrieval_log(retrieval_records)

        completed_tasks.add(task_id)

        save_json(
            {
                "completed_tasks":
                    sorted(completed_tasks)
            },
            PROGRESS_FILE
        )

        processed_tasks += 1

        print("Task saved successfully.")

    # =====================================================
    # 8. Final summary
    # =====================================================

    print("\n========== BATCH SUMMARY ==========")

    print("Tasks scheduled:", len(tasks))

    print(
        "Scheduled tasks completed:",
        sum(
            f"{sku}|{date}" in completed_tasks
            for sku, date in tasks
        )
    )

    print("New tasks processed:", processed_tasks)

    print("Successful API batches:", api_calls)

    print("Cache hits:", cache_hits)

    print("New extractions:", new_extractions)

    print(
        "Total cached SKU-document pairs:",
        len(cache["records"])
    )

    if RESULT_FILE.exists():

        results = pd.read_csv(RESULT_FILE)

        print("Total extraction rows:", len(results))

        print("\nSignal distribution:")

        print(
            results["signal_type"].value_counts()
        )

        print("\nImpact direction distribution:")

        print(
            results["impact_direction"].value_counts()
        )

        print("\nEvidence verification:")

        print(
            results["evidence_verified"].value_counts()
        )

        print("\nUsable inventory risk records:")

        print(
            results["usable_for_risk"].value_counts()
        )

    print("\nBatch extraction completed.")


if __name__ == "__main__":

    run_batch()
