from evaluation.metrics import (
    automation_success_rate,
    boundary_and_confusion_analysis,
    char_error_rate,
    document_success_rate,
    entity_prf,
    exact_text_match,
    label_consistency,
    span_accuracy,
    word_error_rate,
)


class Evaluator:
    def evaluate_ocr(self, prediction, ground_truth):
        return {
            "cer": char_error_rate(prediction["text"], ground_truth["text"]),
            "wer": word_error_rate(prediction["words"], ground_truth["words"]),
            "exact_match": exact_text_match(prediction["text"], ground_truth["text"]),
        }

    def evaluate_ner(self, prediction, ground_truth):
        return {
            "span_accuracy": span_accuracy(prediction["entities"], ground_truth["entities"]),
            "label_consistency": label_consistency(prediction["entities"], ground_truth["entities"]),
            "labeled": entity_prf(prediction["entities"], ground_truth["entities"], include_label=True),
            "unlabeled": entity_prf(prediction["entities"], ground_truth["entities"], include_label=False),
            "boundary_analysis": boundary_and_confusion_analysis(
                prediction["entities"], ground_truth["entities"]
            ),
        }

    def summarize_document_metrics(self, doc_metrics, success_threshold):
        return {
            "document_success_rate": document_success_rate(doc_metrics, success_threshold),
            "automation_success_rate": automation_success_rate(doc_metrics),
        }
