# Baseline Evaluation Report

## Part 1: Evaluating Information Extraction LLMs (NER)

### HEADING 1: Understanding of Information Extraction LLMs
- Model: urchade/gliner_medium-v2.1
- Train samples: 10
- Test samples: 10
- Labels: question, answer, header

### HEADING 2: Training Evaluation for Span Accuracy and Label Consistency
- Span accuracy: 0.0000
- Label consistency: 0.0000
- Labeled precision / recall / F1: 0.0000 / 0.0000 / 0.0000
- Unlabeled precision / recall / F1: 0.0000 / 0.0000 / 0.0000

### HEADING 3: Boundary Errors and Entity Confusion Analysis
- Boundary errors: 0
- Missed entities: 578
- Spurious entities: 0
- Label confusion: {}

### HEADING 4: Robustness to Noisy and Adversarial Text at Inference
- Baseline note: This recreation uses GLiNER on TrOCR full-page text without layout grounding.

### HEADING 5: Downstream Extraction Accuracy and Error Propagation
- Clean document success rate: 0.0000
- Clean automation success rate: 0.0000

## Part 2: Evaluating Document Understanding LLMs (OCR)

### HEADING 6: OCR Based Document Understanding LLMs
- OCR model: microsoft/trocr-base-printed
- Test samples: 10
- Benchmark note: Full-page TrOCR predictions are compared against FUNSD joined word text.

### HEADING 7: Training Evaluation for Text Layout Grounding and Transcription Accuracy
- CER: 0.9928
- WER: 0.9996
- Exact match rate: 0.0000

### HEADING 8: Sensitivity to Image Quality and Resolution at Inference
- Baseline note: No explicit image perturbation stage is included in this recreation.

### HEADING 9: Latency and Throughput in Document Processing
- Avg OCR+NER latency (ms): 1589.8640
- Throughput (docs/sec): 0.6290

### HEADING 10: Document Processing Accuracy and Automation Success
- OCR exact match rate: 0.0000
- End-to-end clean automation success: 0.0000
