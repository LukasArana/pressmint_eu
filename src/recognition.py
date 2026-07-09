import re
import tempfile
from pathlib import Path

from . import default_glm_model

_SPECIAL_TOKEN_RE = re.compile(r'<\|[^|]+\|>')
PROMPT = 'Text Recognition:'


class Recognizer:
    """Wraps a GLM-OCR model loaded once and reused across pages."""

    def __init__(self, model_id=None, batch_size=16):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.model_id = model_id or default_glm_model()
        self.batch_size = batch_size
        self._torch = torch
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, torch_dtype='auto', device_map='auto'
        ).eval()
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        # Batched generation needs left padding so all prompts end at the same
        # position, and a pad token to fill the shorter prompts with.
        self.processor.tokenizer.padding_side = 'left'
        if self.processor.tokenizer.pad_token is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

    def recognize(self, crops, max_new_tokens=8192):
        """Transcribe a list of RGB PIL line images. Returns a list of strings.

        Crops are processed in batches of self.batch_size with a single
        generate() call per batch instead of one call per crop.
        """
        predictions = []
        with tempfile.TemporaryDirectory() as tmpdir:
            conversations = []
            for i, crop in enumerate(crops):
                tmp_path = str(Path(tmpdir) / f'line_{i:04d}.png')
                crop.save(tmp_path)
                conversations.append([{'role': 'user', 'content': [
                    {'type': 'image', 'url': tmp_path},
                    {'type': 'text', 'text': PROMPT},
                ]}])
            for start in range(0, len(conversations), self.batch_size):
                batch = conversations[start:start + self.batch_size]
                inputs = self.processor.apply_chat_template(
                    batch, tokenize=True, add_generation_prompt=True,
                    return_dict=True, return_tensors='pt', padding=True,
                ).to(self.model.device)
                inputs.pop('token_type_ids', None)
                with self._torch.inference_mode():
                    ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
                texts = self.processor.batch_decode(
                    ids[:, inputs['input_ids'].shape[1]:], skip_special_tokens=False)
                predictions.extend(_SPECIAL_TOKEN_RE.sub('', t).strip() for t in texts)
        return predictions
