from gliner import GLiNER


class NERModel:
    def __init__(self, model_name="urchade/gliner_medium-v2.1", labels=None):
        self.model_name = model_name
        self.labels = labels or ["question", "answer", "header"]
        self.model = GLiNER.from_pretrained(model_name)

    def predict(self, text):
        raw_entities = self.model.predict_entities(text, self.labels)
        entities = []

        for item in raw_entities:
            start = int(item["start"])
            end = int(item["end"])
            label = str(item["label"]).lower()
            entities.append(
                {
                    "text": text[start:end],
                    "label": label,
                    "start": start,
                    "end": end,
                }
            )

        entities.sort(key=lambda entity: (entity["start"], entity["end"], entity["label"]))
        return {
            "text": text,
            "entities": entities,
        }
