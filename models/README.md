# Models

This directory contains every model the pipeline needs, so the repository is
fully self-contained and runs offline. The weight files are excluded from git
(see `.gitignore`); if you cloned this repository without them, restore them as
described below.

## `pero/` — PeroOCR layout analysis (segmentation)

| File | Size | Role |
|------|------|------|
| `ParseNet_296000.pt` (+ `.pt.cpu`) | 122 MB | Layout / baseline detection (ParseNet) |
| `OCR_350000.pt` (+ `.pt.cpu`) | 66 MB | PeroOCR's own CRNN recognizer (optional, off by default) |
| `ocr_engine.json` | — | Recognizer definition (checkpoint path is relative) |

Source: [PERO OCR project, Brno University of Technology](https://pero.fit.vutbr.cz/).
The paths are wired up in `config/pero_ocr.ini`, which is resolved relative to
the repository root — nothing to edit after cloning.

## `glm-ocr/` — GLM-OCR (text recognition)

A local snapshot of [`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR)
(~2.5 GB). The code uses this directory automatically when present; if it is
missing, it falls back to downloading from the Hugging Face Hub. To restore it
manually:

```bash
hf download zai-org/GLM-OCR --local-dir models/glm-ocr
```
