"""Range-based anomaly detection metrics (paper definition)."""

from __future__ import annotations


def segments_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return not (a[1] < b[0] or b[1] < a[0])


def compute_segment_metrics(
    predicted_segments: list[tuple[int, int]],
    true_segments: list[tuple[int, int]],
) -> dict[str, int]:
    """
    Compute TP, FP, FN using the paper's segment-level definitions.

    - TP: one per true segment if any predicted segment overlaps it
    - FN: true segments with no overlapping prediction
    - FP: predicted segments with no overlapping true segment
    """
    matched_true: set[int] = set()
    matched_pred: set[int] = set()

    for ti, true_seg in enumerate(true_segments):
        for pi, pred_seg in enumerate(predicted_segments):
            if segments_overlap(true_seg, pred_seg):
                matched_true.add(ti)
                matched_pred.add(pi)

    tp = len(matched_true)
    fn = len(true_segments) - tp
    fp = len(predicted_segments) - len(matched_pred)

    return {"tp": tp, "fp": fp, "fn": fn}


def precision_recall_fbeta(tp: int, fp: int, fn: int, beta: float = 0.5) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall == 0:
        fbeta = 0.0
    else:
        fbeta = (1 + beta**2) * precision * recall / (beta**2 * precision + recall)
    return {"precision": precision, "recall": recall, f"f{beta:g}": fbeta}
