# Lifecycle-Aware Multi-SKU Inventory Replenishment and Product Discontinuation Using RAG, LLM and Knowledge Graphs

This research prototype investigates whether lifecycle information extracted from external documents can support joint inventory replenishment and product phase-out decisions. It represents a synthetic electronics retailer managing eight SKUs across four product families over 36 monthly periods (January 2023–December 2025), with 100 synthetic external documents and corresponding ground-truth annotations.

## Research framework

![Research framework](outputs/figures/fig01_research_framework.png)

The pipeline retrieves temporally eligible, SKU-relevant documents using sentence embeddings and FAISS, extracts structured lifecycle signals with an LLM, constructs temporal knowledge graph features, and evaluates rule-based inventory policies. It compares:

- **M1:** Structured inventory baseline.
- **M2:** RAG–LLM-enhanced policy.
- **M3:** Knowledge graph-enhanced policy.

Parameter calibration uses July–December 2024; the final test period is January–December 2025, with earlier observations providing historical information.

## Repository guide

| Path | Contents |
| --- | --- |
| `data/` | Committed synthetic SKU master, monthly inventory, external documents and ground-truth labels |
| `src/` | Data generation, retrieval, extraction, graph construction, evaluation, policy simulation and visualisation scripts |
| `outputs/extraction_evaluation/` | Extraction metrics, retrieval coverage, field accuracy and pair-level diagnostics |
| `outputs/experiment_v2/` | Final comparative results, calibrated parameters and detailed test-period records |
| `outputs/figures/` | Research figures in PNG and PDF formats |
| `outputs/` | Intermediate features, saved extraction results, retrieval logs, cache and graph exports |

`src/comparative_experiment.py` implements the final experiment. The earlier `src/comparative_experiment_v1.py` and distinct preliminary outputs are retained for transparency. Use the V2 results for the final report.

## Installation

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/lilacsfav/lifecycle-aware-inventory-management.git
cd lifecycle-aware-inventory-management
python -m venv .venv
```

Activate it using `source .venv/bin/activate` on macOS/Linux or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The dependency list identifies the required packages; exact versions from the original experimental environment were not recorded.

## Reproducing the reported results

From the repository root, run:

```bash
python src/evaluate_llm_extraction.py
python src/generate_kg_features.py
python src/comparative_experiment.py
python src/visualise_results.py
```

These scripts use the committed datasets and saved LLM extractions. No new LLM API calls are required. They regenerate the extraction evaluation, integrated monthly features, final comparative results and figures. The input CSVs in `data/` are the authoritative experimental dataset; rerunning data generation is unnecessary for reproducing the reported results.

### Optional: repeat retrieval and LLM extraction

The original retrieval pipeline uses `sentence-transformers/all-MiniLM-L6-v2`. The extraction script defaults to `gpt-5.4-mini`, configurable through `OPENAI_MODEL`.

To run the batch extraction script, configure an OpenAI API key locally using the `OPENAI_API_KEY` environment variable (or an untracked root `.env` file), then run:

```bash
python src/batch_extraction.py
```

An internet connection, access to the configured model and possible API charges are required. The batch script resumes from its saved progress and cache. For an independent fresh extraction experiment, work in a separate checkout and move the existing extraction cache, batch progress, extracted signals and retrieval log out of its outputs directory before running. Never commit API keys. Fresh model runs may differ from the saved outputs.

## Main findings

The final test-period comparisons are recorded in [model_comparison.csv](outputs/experiment_v2/model_comparison.csv).

| Model | Total profit | Holding cost | Stockout units | Fulfilment rate |
| --- | ---: | ---: | ---: | ---: |
| M1 | 1,437,362.69 | 34,787.31 | 2 | 99.972% |
| M2 | 1,435,758.73 | 32,091.27 | 22 | 99.694% |
| M3 | 1,435,758.73 | 32,091.27 | 22 | 99.694% |

M2 and M3 reduce holding costs relative to M1 but incur more stockouts and slightly lower profit. No SKU is phased out or discontinued during the final test period. The knowledge graph does not provide an incremental performance improvement over M2 under the selected parameters.

The extraction evaluation records conditional negative-risk micro-F1 of 1.000 on retrieved annotated pairs and end-to-end negative-risk micro-F1 of 0.793, reflecting the effect of incomplete retrieval. Overall annotated-pair retrieval coverage is 57%. See [extraction metrics](outputs/extraction_evaluation/extraction_metrics.csv) and [retrieval coverage](outputs/extraction_evaluation/retrieval_coverage.csv).

## Scope and limitations

This is a synthetic-data, rule-based research prototype, not a validated commercial inventory system. The results are specific to the simulated demand and cost settings. The framework does not implement reinforcement learning, and the results do not establish a causal benefit from lifecycle information or improved discontinuation decisions. Future research could extend the framework to real retailer data, alternative lifecycle scenarios and optimised sequential policies.
