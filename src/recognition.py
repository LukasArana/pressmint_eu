import re
import tempfile
from pathlib import Path

from . import default_glm_model

_SPECIAL_TOKEN_RE = re.compile(r'<\|[^|]+\|>')
PROMPT = 'Text Recognition:'


class Recognizer:
    """Wraps a GLM-OCR model loaded once and reused across pages."""

    def __init__(self, model_id=None):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.model_id = model_id or default_glm_model()
        self._torch = torch
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, torch_dtype='auto', device_map='auto'
        ).eval()
        self.processor = AutoProcessor.from_pretrained(self.model_id)

    def recognize(self, crops, max_new_tokens=8192):
        """Transcribe a list of RGB PIL line images. Returns a list of strings."""
        predictions = []
        with tempfile.TemporaryDirectory() as tmpdir:
            for i, crop in enumerate(crops):
                tmp_path = str(Path(tmpdir) / f'line_{i:04d}.png')
                crop.save(tmp_path)
                messages = [{'role': 'user', 'content': [
                    {'type': 'image', 'url': tmp_path},
                    {'type': 'text', 'text': PROMPT},
                ]}]
                inputs = self.processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    return_dict=True, return_tensors='pt'
                ).to(self.model.device)
                inputs.pop('token_type_ids', None)
                with self._torch.inference_mode():
                    ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
                text = self.processor.decode(
                    ids[0][inputs['input_ids'].shape[1]:], skip_special_tokens=False)
                predictions.append(_SPECIAL_TOKEN_RE.sub('', text).strip())
        return predictions
