"""Offline, corpus-level extraction evaluation. No API calls."""
import csv
from pathlib import Path
from collections import Counter
from datetime import date

ROOT = Path(__file__).resolve().parents[1]
DATA, OUTPUTS = ROOT / "data", ROOT / "outputs"
RESULTS = OUTPUTS / "extraction_evaluation"
TYPES = ("cannibalisation", "obsolescence")
FIELDS = ("affected_sku", "related_sku", "signal_type",
          "impact_direction", "signal_strength")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def key(row):
    return row["target_sku"], row["document_id"]


def yes(value):
    return value.lower() == "true"


def score(scope, label, gold, pred):
    tp, fp, fn = len(gold & pred), len(pred - gold), len(gold - pred)
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    return dict(scope=scope, signal_type=label, TP=tp, FP=fp, FN=fn,
                precision=p, recall=r, f1=2*p*r/(p+r) if p+r else 0,
                gold_support=len(gold))


def main():
    truth = read(DATA / "external_ground_truth.csv")
    docs = read(DATA / "external_documents.csv")
    extracted = read(OUTPUTS / "all_extracted_signals.csv")
    retrieval = read(OUTPUTS / "batch_retrieval_log.csv")
    doc_map = {r["document_id"]: r for r in docs}
    gold = {(r["affected_sku"], r["document_id"]): r for r in truth}
    assert len(doc_map) == len(docs)
    assert len(gold) == len(truth)
    assert {r["document_id"] for r in truth} == set(doc_map)
    assert len(truth) == len(doc_map), "Expected one focal label per document"

    # Check retrieval/extraction coverage and temporal consistency.
    task_key = lambda r: (*key(r), r["decision_date"])
    assert Counter(map(task_key, retrieval)) == Counter(map(task_key, extracted))
    for r in retrieval:
        assert r["publication_date"] == doc_map[r["document_id"]]["publication_date"]
        assert date.fromisoformat(r["publication_date"]) <= date.fromisoformat(r["decision_date"])

    # Cache repeats are not independent predictions.
    pred = {}
    invariant = FIELDS + ("usable_for_risk", "evidence_verified", "valid_document_id")
    for r in extracted:
        k = key(r)
        if k in pred:
            assert all(r[c] == pred[k][c] for c in invariant), f"Conflicting cached pair: {k}"
        else:
            pred[k] = r

    matched = set(gold) & set(pred)
    rows = []
    coverage = []
    for t in (*TYPES, "all_lifecycle", "none", "all_documents"):
        labels = set(TYPES) if t == "all_lifecycle" else {t}
        relevant = set(gold) if t == "all_documents" else {
            k for k, r in gold.items() if r["signal_type"] in labels}
        n = len(relevant & set(pred))
        coverage.append(dict(signal_type=t, annotated_pairs=len(relevant),
                             retrieved_pairs=n, missed_pairs=len(relevant)-n,
                             coverage=n/len(relevant) if relevant else 0))

    # Conditional extraction quality: only focal SKU/document pairs with a
    # corresponding annotation. Score classes independently then micro-average.
    def events(keys, mapping, types, negative=False):
        return {(k[0], k[1], mapping[k]["signal_type"]) for k in keys
                if mapping[k]["signal_type"] in types
                and (not negative or mapping[k]["impact_direction"] == "negative")}

    for t in (*TYPES, "micro"):
        types = set(TYPES) if t == "micro" else {t}
        rows.append(score("conditional_signal_type", t,
                          events(matched, gold, types),
                          events(matched, pred, types)))

        # Decision-facing evaluation: actionable negative risks only.
        # Mixed/uncertain labels are not definite negative risks.
        g_all = events(set(gold), gold, types, negative=True)
        p_all = {(k[0], k[1], r["signal_type"]) for k, r in pred.items()
                 if r["signal_type"] in types and r["affected_sku"] == k[0]
                 and r["impact_direction"] == "negative"
                 and yes(r["usable_for_risk"])}
        rows.append(score("conditional_negative_risk", t,
                          {e for e in g_all if e[:2] in matched},
                          {e for e in p_all if e[:2] in matched}))
        rows.append(score("end_to_end_negative_risk", t, g_all, p_all))

    # Field agreement is meaningful only where the focal annotation exists.
    field_rows = []
    for field in FIELDS + ("all_five_fields",):
        count = sum(all(gold[k][c] == pred[k][c]
                        for c in (FIELDS if field == "all_five_fields" else (field,)))
                    for k in matched)
        field_rows.append(dict(field=field, correct=count, total=len(matched),
                               accuracy=count/len(matched) if matched else 0))

    details = []
    for k in sorted(set(gold) | set(pred)):
        g, p = gold.get(k, {}), pred.get(k, {})
        gold_risk = g.get("signal_type") if g.get("impact_direction") == "negative" else ""
        pred_risk = p.get("signal_type") if (p.get("signal_type") in TYPES and
            p.get("affected_sku") == k[0] and p.get("impact_direction") == "negative"
            and yes(p.get("usable_for_risk", "false"))) else ""
        details.append(dict(target_sku=k[0], document_id=k[1],
                            annotated_focal_pair=bool(g), retrieved=bool(p),
                            gold_negative_risk=gold_risk, predicted_negative_risk=pred_risk,
                            **{f"gold_{c}": g.get(c, "") for c in FIELDS},
                            **{f"pred_{c}": p.get(c, "") for c in FIELDS},
                            gold_evidence=g.get("evidence", ""), pred_evidence=p.get("evidence", ""),
                            document_text=doc_map[k[1]]["content"]))

    RESULTS.mkdir(exist_ok=True)
    write("extraction_metrics.csv", rows)
    write("retrieval_coverage.csv", coverage)
    write("field_accuracy.csv", field_rows)
    write("pair_diagnostics.csv", details)
    print("Raw extraction rows:", len(extracted))
    print("Unique retrieved SKU-document pairs:", len(pred))
    print("Distinct retrieved documents:", len({k[1] for k in pred}))
    print("Retrieved annotated focal pairs:", len(matched), "/", len(gold))
    print("Evidence-verified unique pairs:", sum(yes(r["evidence_verified"]) for r in pred.values()))
    print("\nMETRICS (precision/recall/F1 are fractions)")
    for r in rows:
        print(f"{r['scope']:30} {r['signal_type']:15} "
              f"TP={r['TP']:2} FP={r['FP']:2} FN={r['FN']:2} "
              f"P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f}")
    print("\nRETRIEVAL COVERAGE")
    for r in coverage:
        print(r["signal_type"], r["retrieved_pairs"], "/", r["annotated_pairs"])
    print("\nFIELD AGREEMENT")
    for r in field_rows:
        print(r["field"], r["correct"], "/", r["total"], f"({r['accuracy']:.2%})")
    print("\nSaved:", RESULTS)


if __name__ == "__main__":
    main()
