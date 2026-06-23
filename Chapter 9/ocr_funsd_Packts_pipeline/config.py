MODEL_CONFIG = {
    "ocr_model": "microsoft/trocr-base-printed",
    "ner_model": "urchade/gliner_medium-v2.1",
    "ner_labels": ["question", "answer", "header"],
}

DATA_CONFIG = {
    "train_samples": 10,
    "test_samples": 10,
    "artifact_dir": "artifacts",
}

EVAL_CONFIG = {
    "random_seed": 7,
    "document_success_f1_threshold": 0.5,
}
