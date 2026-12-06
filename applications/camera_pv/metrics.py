"""Binary occupancy metrics; rows are true class, columns predicted class."""


def occupancy_metrics(labels, predictions) -> dict:
    labels, predictions = tuple(labels), tuple(predictions)
    if not labels or len(labels) != len(predictions):
        raise ValueError("metrics require matching nonempty labels and predictions")
    if any(type(x) is not int or x not in (0, 1) for x in (*labels, *predictions)):
        raise ValueError("metrics require labeled binary inputs; exclude unlabeled examples")
    matrix = [[0, 0], [0, 0]]
    for label, prediction in zip(labels, predictions):
        matrix[label][prediction] += 1

    def divide(numerator, denominator):
        return numerator / denominator if denominator else None

    tn, fp = matrix[0]
    fn, tp = matrix[1]
    recall_free, recall_occupied = divide(tn, tn + fp), divide(tp, tp + fn)
    f1_free, f1_occupied = divide(2 * tn, 2 * tn + fp + fn), divide(2 * tp, 2 * tp + fp + fn)
    return {
        "count": len(labels), "confusion_true_rows_predicted_columns": matrix,
        "class_order": ["free", "occupied"], "accuracy": (tn + tp) / len(labels),
        "balanced_accuracy": (recall_free + recall_occupied) / 2
        if recall_free is not None and recall_occupied is not None else None,
        "macro_f1": (f1_free + f1_occupied) / 2
        if f1_free is not None and f1_occupied is not None else None,
        "recall_free": recall_free, "recall_occupied": recall_occupied,
        "false_free_count": fn, "false_free_rate_on_occupied": divide(fn, tp + fn),
        "error_fraction_among_predicted_free": divide(fn, tn + fn),
    }
