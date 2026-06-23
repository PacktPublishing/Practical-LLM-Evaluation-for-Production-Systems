import csv
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from config import DATA_CONFIG, EVAL_CONFIG, MODEL_CONFIG
from data.funsd_loader import FUNSDLoader
from evaluation.evaluator import Evaluator
from pipeline.ner_model import NERModel
from pipeline.ocr_model import OCRModel
from pipeline.orchestrator import OCRNERPipeline


def average(values):
    return sum(values) / len(values) if values else 0.0


def aggregate_boundary(boundary_reports):
    totals = Counter()
    confusion = Counter()
    for report in boundary_reports:
        totals["boundary_errors"] += report["boundary_errors"]
        totals["missed_entities"] += report["missed_entities"]
        totals["spurious_entities"] += report["spurious_entities"]
        confusion.update(report["label_confusion"])
    totals["label_confusion"] = dict(confusion)
    return dict(totals)


def summarize_ocr(results):
    return {
        "avg_cer": sum(item["metrics"]["cer"] for item in results) / len(results) if results else 0.0,
        "avg_wer": sum(item["metrics"]["wer"] for item in results) / len(results) if results else 0.0,
        "exact_match_rate": sum(1.0 if item["metrics"]["exact_match"] else 0.0 for item in results) / len(results) if results else 0.0,
        "avg_latency_ms": average([item["latency_ms"] for item in results]),
        "throughput_docs_per_sec": (
            len(results) / (sum(item["latency_ms"] for item in results) / 1000.0)
            if results
            else 0.0
        ),
    }


def summarize_ner(results, success_threshold, evaluator):
    document_metrics = [
        {
            "labeled_f1": item["metrics"]["labeled"]["f1"],
            "ocr_has_text": bool(item["ocr_text"].strip()),
            "has_correct_entity": item["metrics"]["labeled"]["true_positives"] > 0,
        }
        for item in results
    ]
    return {
        "span_accuracy": average([item["metrics"]["span_accuracy"] for item in results]),
        "label_consistency": average([item["metrics"]["label_consistency"] for item in results]),
        "labeled_precision": average([item["metrics"]["labeled"]["precision"] for item in results]),
        "labeled_recall": average([item["metrics"]["labeled"]["recall"] for item in results]),
        "labeled_f1": average([item["metrics"]["labeled"]["f1"] for item in results]),
        "unlabeled_precision": average([item["metrics"]["unlabeled"]["precision"] for item in results]),
        "unlabeled_recall": average([item["metrics"]["unlabeled"]["recall"] for item in results]),
        "unlabeled_f1": average([item["metrics"]["unlabeled"]["f1"] for item in results]),
        "avg_latency_ms": average([item["latency_ms"] for item in results]),
        "throughput_docs_per_sec": (
            len(results) / (sum(item["latency_ms"] for item in results) / 1000.0)
            if results
            else 0.0
        ),
        "boundary_analysis": aggregate_boundary([item["metrics"]["boundary_analysis"] for item in results]),
        "downstream": evaluator.summarize_document_metrics(document_metrics, success_threshold),
    }


def run_benchmark(samples, pipeline, evaluator):
    ocr_results = []
    ner_results = []

    for sample in samples:
        start = time.perf_counter()
        prediction = pipeline.run(sample)
        latency_ms = (time.perf_counter() - start) * 1000

        ocr_metrics = evaluator.evaluate_ocr(prediction["ocr"], sample)
        ner_metrics = evaluator.evaluate_ner(prediction["ner"], sample)

        ocr_results.append(
            {
                "sample_id": sample["id"],
                "split": sample["split"],
                "latency_ms": latency_ms,
                "metrics": ocr_metrics,
                "text": prediction["ocr"]["text"],
            }
        )
        ner_results.append(
            {
                "sample_id": sample["id"],
                "split": sample["split"],
                "latency_ms": latency_ms,
                "metrics": ner_metrics,
                "ocr_text": prediction["ocr"]["text"],
                "predicted_entities": prediction["ner"]["entities"],
            }
        )

    return ocr_results, ner_results


def build_report(summary):
    part1 = summary["part_1"]
    part2 = summary["part_2"]
    return f"""# Baseline Evaluation Report

## Part 1: Evaluating Information Extraction LLMs (NER)

### HEADING 1: Understanding of Information Extraction LLMs
- Model: {part1["understanding"]["model_name"]}
- Train samples: {part1["understanding"]["train_samples"]}
- Test samples: {part1["understanding"]["test_samples"]}
- Labels: {", ".join(part1["understanding"]["labels"])}

### HEADING 2: Training Evaluation for Span Accuracy and Label Consistency
- Span accuracy: {part1["training_eval"]["span_accuracy"]:.4f}
- Label consistency: {part1["training_eval"]["label_consistency"]:.4f}
- Labeled precision / recall / F1: {part1["training_eval"]["labeled_precision"]:.4f} / {part1["training_eval"]["labeled_recall"]:.4f} / {part1["training_eval"]["labeled_f1"]:.4f}
- Unlabeled precision / recall / F1: {part1["training_eval"]["unlabeled_precision"]:.4f} / {part1["training_eval"]["unlabeled_recall"]:.4f} / {part1["training_eval"]["unlabeled_f1"]:.4f}

### HEADING 3: Boundary Errors and Entity Confusion Analysis
- Boundary errors: {part1["boundary_analysis"]["boundary_errors"]}
- Missed entities: {part1["boundary_analysis"]["missed_entities"]}
- Spurious entities: {part1["boundary_analysis"]["spurious_entities"]}
- Label confusion: {json.dumps(part1["boundary_analysis"]["label_confusion"])}

### HEADING 4: Robustness to Noisy and Adversarial Text at Inference
- Baseline note: This recreation uses GLiNER on TrOCR full-page text without layout grounding.

### HEADING 5: Downstream Extraction Accuracy and Error Propagation
- Clean document success rate: {part1["downstream"]["clean_document_success_rate"]:.4f}
- Clean automation success rate: {part1["downstream"]["clean_automation_success_rate"]:.4f}

## Part 2: Evaluating Document Understanding LLMs (OCR)

### HEADING 6: OCR Based Document Understanding LLMs
- OCR model: {part2["understanding"]["model_name"]}
- Test samples: {part2["understanding"]["test_samples"]}
- Benchmark note: Full-page TrOCR predictions are compared against FUNSD joined word text.

### HEADING 7: Training Evaluation for Text Layout Grounding and Transcription Accuracy
- CER: {part2["training_eval"]["avg_cer"]:.4f}
- WER: {part2["training_eval"]["avg_wer"]:.4f}
- Exact match rate: {part2["training_eval"]["exact_match_rate"]:.4f}

### HEADING 8: Sensitivity to Image Quality and Resolution at Inference
- Baseline note: No explicit image perturbation stage is included in this recreation.

### HEADING 9: Latency and Throughput in Document Processing
- Avg OCR+NER latency (ms): {part2["latency"]["avg_latency_ms"]:.4f}
- Throughput (docs/sec): {part2["latency"]["throughput_docs_per_sec"]:.4f}

### HEADING 10: Document Processing Accuracy and Automation Success
- OCR exact match rate: {part2["automation"]["ocr_exact_match_rate"]:.4f}
- End-to-end clean automation success: {part2["automation"]["end_to_end_clean_success"]:.4f}
"""


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    evaluator = Evaluator()
    ocr_model = OCRModel(MODEL_CONFIG["ocr_model"])
    ner_model = NERModel(MODEL_CONFIG["ner_model"], MODEL_CONFIG["ner_labels"])
    pipeline = OCRNERPipeline(ocr_model, ner_model)

    train_samples = FUNSDLoader("train", DATA_CONFIG["train_samples"]).get_samples()
    test_samples = FUNSDLoader("test", DATA_CONFIG["test_samples"]).get_samples()

    train_ocr_results, train_ner_results = run_benchmark(train_samples, pipeline, evaluator)
    test_ocr_results, test_ner_results = run_benchmark(test_samples, pipeline, evaluator)

    train_ner_summary = summarize_ner(train_ner_results, EVAL_CONFIG["document_success_f1_threshold"], evaluator)
    test_ner_summary = summarize_ner(test_ner_results, EVAL_CONFIG["document_success_f1_threshold"], evaluator)
    test_ocr_summary = summarize_ocr(test_ocr_results)

    summary = {
        "timestamp": datetime.now().isoformat(),
        "pipeline_type": "baseline_trocr_gliner",
        "part_1": {
            "understanding": {
                "model_name": MODEL_CONFIG["ner_model"],
                "train_samples": len(train_samples),
                "test_samples": len(test_samples),
                "labels": MODEL_CONFIG["ner_labels"],
            },
            "training_eval": {
                "span_accuracy": train_ner_summary["span_accuracy"],
                "label_consistency": train_ner_summary["label_consistency"],
                "labeled_precision": train_ner_summary["labeled_precision"],
                "labeled_recall": train_ner_summary["labeled_recall"],
                "labeled_f1": train_ner_summary["labeled_f1"],
                "unlabeled_precision": train_ner_summary["unlabeled_precision"],
                "unlabeled_recall": train_ner_summary["unlabeled_recall"],
                "unlabeled_f1": train_ner_summary["unlabeled_f1"],
            },
            "boundary_analysis": train_ner_summary["boundary_analysis"],
            "downstream": {
                "clean_document_success_rate": test_ner_summary["downstream"]["document_success_rate"],
                "clean_automation_success_rate": test_ner_summary["downstream"]["automation_success_rate"],
            },
            "latency": {
                "avg_latency_ms": test_ner_summary["avg_latency_ms"],
                "throughput_docs_per_sec": test_ner_summary["throughput_docs_per_sec"],
            },
        },
        "part_2": {
            "understanding": {
                "model_name": MODEL_CONFIG["ocr_model"],
                "test_samples": len(test_samples),
            },
            "training_eval": test_ocr_summary,
            "latency": {
                "avg_latency_ms": test_ocr_summary["avg_latency_ms"],
                "throughput_docs_per_sec": test_ocr_summary["throughput_docs_per_sec"],
            },
            "automation": {
                "ocr_exact_match_rate": test_ocr_summary["exact_match_rate"],
                "end_to_end_clean_success": test_ner_summary["downstream"]["automation_success_rate"],
            },
        },
    }

    artifact_dir = Path(DATA_CONFIG["artifact_dir"])
    artifact_dir.mkdir(parents=True, exist_ok=True)

    summary_path = artifact_dir / "evaluation_summary.json"
    report_path = artifact_dir / "evaluation_report.md"
    ner_csv_path = artifact_dir / "ner_metrics.csv"
    ocr_csv_path = artifact_dir / "ocr_metrics.csv"
    details_path = artifact_dir / "evaluation_details.json"

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_path.write_text(build_report(summary), encoding="utf-8")
    details_path.write_text(
        json.dumps(
            {
                "train_ocr_results": train_ocr_results,
                "test_ocr_results": test_ocr_results,
                "train_ner_results": train_ner_results,
                "test_ner_results": test_ner_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    ner_rows = []
    for bucket_name, bucket in [("train", train_ner_results), ("test", test_ner_results)]:
        for item in bucket:
            ner_rows.append(
                {
                    "bucket": bucket_name,
                    "sample_id": item["sample_id"],
                    "latency_ms": item["latency_ms"],
                    "span_accuracy": item["metrics"]["span_accuracy"],
                    "label_consistency": item["metrics"]["label_consistency"],
                    "labeled_precision": item["metrics"]["labeled"]["precision"],
                    "labeled_recall": item["metrics"]["labeled"]["recall"],
                    "labeled_f1": item["metrics"]["labeled"]["f1"],
                    "unlabeled_precision": item["metrics"]["unlabeled"]["precision"],
                    "unlabeled_recall": item["metrics"]["unlabeled"]["recall"],
                    "unlabeled_f1": item["metrics"]["unlabeled"]["f1"],
                }
            )

    write_csv(
        ner_csv_path,
        ner_rows,
        [
            "bucket",
            "sample_id",
            "latency_ms",
            "span_accuracy",
            "label_consistency",
            "labeled_precision",
            "labeled_recall",
            "labeled_f1",
            "unlabeled_precision",
            "unlabeled_recall",
            "unlabeled_f1",
        ],
    )

    ocr_rows = []
    for bucket_name, bucket in [("train", train_ocr_results), ("test", test_ocr_results)]:
        for item in bucket:
            ocr_rows.append(
                {
                    "bucket": bucket_name,
                    "sample_id": item["sample_id"],
                    "latency_ms": item["latency_ms"],
                    "cer": item["metrics"]["cer"],
                    "wer": item["metrics"]["wer"],
                    "exact_match": item["metrics"]["exact_match"],
                }
            )

    write_csv(ocr_csv_path, ocr_rows, ["bucket", "sample_id", "latency_ms", "cer", "wer", "exact_match"])

    print("Artifacts saved:")
    print(summary_path.resolve())
    print(report_path.resolve())
    print(ner_csv_path.resolve())
    print(ocr_csv_path.resolve())
    print(details_path.resolve())
    print()
    print("Baseline NER labeled F1:", round(summary["part_1"]["training_eval"]["labeled_f1"], 4))
    print("Baseline OCR exact match rate:", round(summary["part_2"]["training_eval"]["exact_match_rate"], 4))


if __name__ == "__main__":
    main()
