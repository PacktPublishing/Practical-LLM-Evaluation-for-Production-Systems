from collections import Counter


def normalize_text(text):
    return " ".join(text.split()).strip()


def levenshtein_distance(seq1, seq2):
    if len(seq1) < len(seq2):
        seq1, seq2 = seq2, seq1

    previous_row = list(range(len(seq2) + 1))
    for index1, item1 in enumerate(seq1, start=1):
        current_row = [index1]
        for index2, item2 in enumerate(seq2, start=1):
            insertions = previous_row[index2] + 1
            deletions = current_row[index2 - 1] + 1
            substitutions = previous_row[index2 - 1] + (item1 != item2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def char_error_rate(pred_text, true_text):
    pred = normalize_text(pred_text)
    true = normalize_text(true_text)
    if not true:
        return 0.0 if not pred else 1.0
    return levenshtein_distance(list(pred), list(true)) / len(true)


def word_error_rate(pred_words, true_words):
    if not true_words:
        return 0.0 if not pred_words else 1.0
    return levenshtein_distance(pred_words, true_words) / len(true_words)


def exact_text_match(pred_text, true_text):
    return normalize_text(pred_text) == normalize_text(true_text)


def _entity_key(entity, include_label=True):
    if include_label:
        return (entity["start"], entity["end"], entity["label"])
    return (entity["start"], entity["end"])


def _overlap(pred_entity, true_entity):
    return not (
        pred_entity["end"] <= true_entity["start"]
        or pred_entity["start"] >= true_entity["end"]
    )


def entity_prf(pred_entities, true_entities, include_label=True):
    pred_set = {_entity_key(entity, include_label) for entity in pred_entities}
    true_set = {_entity_key(entity, include_label) for entity in true_entities}
    true_positives = len(pred_set & true_set)
    precision = true_positives / len(pred_set) if pred_set else 0.0
    recall = true_positives / len(true_set) if true_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": true_positives,
        "predicted": len(pred_set),
        "ground_truth": len(true_set),
    }


def span_accuracy(pred_entities, true_entities):
    return entity_prf(pred_entities, true_entities, include_label=False)["recall"]


def label_consistency(pred_entities, true_entities):
    overlap_pairs = []
    for true_entity in true_entities:
        overlaps = [pred for pred in pred_entities if _overlap(pred, true_entity)]
        if overlaps:
            overlap_pairs.append((overlaps[0], true_entity))

    if not overlap_pairs:
        return 0.0

    consistent = sum(1 for pred, true in overlap_pairs if pred["label"] == true["label"])
    return consistent / len(overlap_pairs)


def boundary_and_confusion_analysis(pred_entities, true_entities):
    boundary_errors = 0
    confusion = Counter()
    matched_true = set()
    matched_pred = set()

    for pred_index, pred_entity in enumerate(pred_entities):
        overlapping = [
            (true_index, true_entity)
            for true_index, true_entity in enumerate(true_entities)
            if _overlap(pred_entity, true_entity)
        ]
        if not overlapping:
            continue

        true_index, true_entity = overlapping[0]
        matched_pred.add(pred_index)
        matched_true.add(true_index)

        same_boundary = (
            pred_entity["start"] == true_entity["start"]
            and pred_entity["end"] == true_entity["end"]
        )
        same_label = pred_entity["label"] == true_entity["label"]

        if not same_boundary:
            boundary_errors += 1
        if not same_label:
            confusion[(true_entity["label"], pred_entity["label"])] += 1

    return {
        "boundary_errors": boundary_errors,
        "missed_entities": len(true_entities) - len(matched_true),
        "spurious_entities": len(pred_entities) - len(matched_pred),
        "label_confusion": {
            f"{true_label}->{pred_label}": count
            for (true_label, pred_label), count in confusion.items()
        },
    }


def document_success_rate(doc_metrics, f1_threshold):
    if not doc_metrics:
        return 0.0
    successes = sum(1 for item in doc_metrics if item["labeled_f1"] >= f1_threshold)
    return successes / len(doc_metrics)


def automation_success_rate(doc_metrics):
    if not doc_metrics:
        return 0.0
    successes = sum(1 for item in doc_metrics if item["ocr_has_text"] and item["has_correct_entity"])
    return successes / len(doc_metrics)
