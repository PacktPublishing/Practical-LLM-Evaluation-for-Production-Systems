class OCRNERPipeline:
    def __init__(self, ocr_model, ner_model):
        self.ocr_model = ocr_model
        self.ner_model = ner_model

    def run(self, sample):
        ocr_result = self.ocr_model.extract(sample)
        ner_result = self.ner_model.predict(ocr_result["text"])
        return {
            "ocr": ocr_result,
            "ner": ner_result,
        }
