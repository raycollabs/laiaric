"""Sample: Score field precision/recall/F1, null precision/recall/F1, evidence accuracy, and calibration error."""


def null_precision_recall(gold_nulls, pred_nulls):
    # Sample: Score 4 gold nulls with 3 predicted true nulls and 1 false positive null. Return precision 0.75 and recall 0.75.
    tp = sum(1 for g, p in zip(gold_nulls, pred_nulls) if g and p)
    fp = sum(1 for g, p in zip(gold_nulls, pred_nulls) if (not g) and p)
    fn = sum(1 for g, p in zip(gold_nulls, pred_nulls) if g and (not p))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def field_exact_f1(gold_values, pred_values):
    # Sample: Compare 2 normalized string/number dicts where 1 matches. Return F1 near 0.5 or exact count.
    keys = set(gold_values) | set(pred_values)
    if not keys:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    matched = 0
    gold_non_null = sum(1 for k in keys if gold_values.get(k) is not None)
    pred_non_null = sum(1 for k in keys if pred_values.get(k) is not None)
    for key in keys:
        gv = gold_values.get(key)
        pv = pred_values.get(key)
        if gv is not None and pv is not None and _norm(gv) == _norm(pv):
            matched += 1
    precision = matched / pred_non_null if pred_non_null else (1.0 if gold_non_null == 0 else 0.0)
    recall = matched / gold_non_null if gold_non_null else (1.0 if pred_non_null == 0 else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _norm(value):
    # Sample: Normalize " Acme  Ltd " to "acme ltd". Preserve ints and floats numerically.
    if isinstance(value, str):
        return " ".join(value.lower().split())
    return value


def expected_calibration_error(confidences, correctness, bins=10):
    # Sample: Compute ECE over 10 probability bins from confidence list and boolean correctness list.
    if not confidences:
        return 0.0
    total = len(confidences)
    ece = 0.0
    for bucket in range(bins):
        lo = bucket / bins
        hi = (bucket + 1) / bins
        indices = [i for i, c in enumerate(confidences) if (lo <= c < hi) or (bucket == bins - 1 and c == 1.0)]
        if not indices:
            continue
        avg_conf = sum(confidences[i] for i in indices) / len(indices)
        avg_acc = sum(1.0 if correctness[i] else 0.0 for i in indices) / len(indices)
        ece += (len(indices) / total) * abs(avg_acc - avg_conf)
    return ece
