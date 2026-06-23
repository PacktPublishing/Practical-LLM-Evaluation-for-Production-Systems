import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


class OCRModel:
    def __init__(self, model_name="microsoft/trocr-base-printed"):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def extract(self, sample):
        pixel_values = self.processor(images=sample["image"], return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(pixel_values, max_new_tokens=512)

        text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        return {
            "model_name": self.model_name,
            "text": text,
            "words": text.split(),
        }
