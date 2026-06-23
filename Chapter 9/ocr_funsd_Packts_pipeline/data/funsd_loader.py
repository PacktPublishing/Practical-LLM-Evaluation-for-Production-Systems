from datasets import load_dataset


class FUNSDLoader:
    def __init__(self, split="train", num_samples=10):
        self.dataset = load_dataset("nielsr/funsd", split=split)
        self.split = split
        self.num_samples = min(num_samples, len(self.dataset))
        self.label_names = self.dataset.features["ner_tags"].feature.names

    def get_samples(self):
        return [self._normalize_item(self.dataset[index]) for index in range(self.num_samples)]

    def _normalize_item(self, item):
        words = item["words"]
        text, spans = self._join_words(words)
        entities = self._build_entities(words, spans, item["ner_tags"])
        return {
            "id": item["id"],
            "split": self.split,
            "image": item["image"].convert("RGB"),
            "words": words,
            "text": text,
            "word_spans": spans,
            "entities": entities,
        }

    def _join_words(self, words):
        text_parts = []
        spans = []
        cursor = 0

        for index, word in enumerate(words):
            if index:
                text_parts.append(" ")
                cursor += 1
            start = cursor
            text_parts.append(word)
            cursor += len(word)
            spans.append((start, cursor))

        return "".join(text_parts), spans

    def _build_entities(self, words, spans, ner_tags):
        entities = []
        current = None

        for word_index, (word, tag_id) in enumerate(zip(words, ner_tags)):
            tag_name = self.label_names[tag_id]
            if tag_name == "O":
                if current:
                    entities.append(current)
                    current = None
                continue

            prefix, label_name = tag_name.split("-", 1)
            label_name = label_name.lower()
            start, end = spans[word_index]

            if prefix == "B" or not current or current["label"] != label_name:
                if current:
                    entities.append(current)
                current = {
                    "text": word,
                    "label": label_name,
                    "start": start,
                    "end": end,
                }
            else:
                current["text"] = f'{current["text"]} {word}'
                current["end"] = end

        if current:
            entities.append(current)

        return entities
