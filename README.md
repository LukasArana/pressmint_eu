# PressMint EU — Historical Press OCR Pipeline

OCR pipeline for the digitisation of historical press, developed at
[HiTZ, Basque Center for Language Technology](https://www.hitz.eus/).
It combines the two best-performing components from our model comparison:

- **Segmentation:** [PeroOCR](https://pero.fit.vutbr.cz/) layout analysis (ParseNet) — detects
  text regions and lines, and produces dewarped line crops in reading order.
- **Recognition:** [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) — transcribes each line crop.

The repository is **self-contained**: all model weights are bundled under
`models/`, configuration uses relative paths, and no network access is needed
at run time.

## Repository structure

```
pressmint_eu/
├── config/
│   └── pero_ocr.ini          PeroOCR page-parser configuration (relative paths)
├── models/
│   ├── pero/                 ParseNet segmentation + PeroOCR recognizer weights
│   └── glm-ocr/              Local snapshot of zai-org/GLM-OCR (~2.5 GB)
├── src/
│   ├── segmentation.py       PeroSegmenter — page → line crops + bboxes
│   ├── recognition.py        Recognizer — line crops → text (GLM-OCR)
│   └── batch_ocr.py          CLI: OCR a whole directory of images
├── scripts/
│   ├── setup_env.sh          One-shot virtualenv setup
│   └── run_batch_ocr.slurm   SLURM job script (1 GPU)
├── data/                     Put input images here (jpg / jpeg / png / pdf)
├── results/                  Output (one sub-directory per input image)
└── requirements.txt
```

## Installation

```bash
git clone <this-repo> && cd pressmint_eu
bash scripts/setup_env.sh          # creates env/ and installs requirements.txt
source env/bin/activate
```

If you cloned without the model weights, see [`models/README.md`](models/README.md)
to restore them.

## Usage

```bash
# OCR every jpg/png/pdf in a directory (GPU recommended for GLM-OCR)
python -m src.batch_ocr data/my_scans

# On the SLURM cluster
sbatch scripts/run_batch_ocr.slurm data/my_scans
```

Results land in `results/<input_dir name>/`, one directory per image:

```
results/my_scans/<image_name>/
├── transcription.txt    full text, one line per detected line
├── result.json          per-line text + bounding boxes, image size, per page
└── lines/               the cropped line images fed to the recognizer
```

Multi-page PDFs are processed page by page (pages are separated by a blank
line in `transcription.txt`). Already-processed images are skipped, so an
interrupted run can simply be relaunched; use `--overwrite` to force
re-processing. See `python -m src.batch_ocr --help` for all options
(`-o` custom output dir, `--no-crops`, `--dpi`, `--glm-model`).

## Using the pipeline from Python

```python
from PIL import Image
from src.segmentation import PeroSegmenter
from src.recognition import Recognizer

segmenter  = PeroSegmenter()
recognizer = Recognizer()

im = Image.open('page.jpg').convert('RGB')
lines = segmenter.segment(im)                    # [(crop, [x0, y0, x1, y1]), ...]
texts = recognizer.recognize([c for c, _ in lines])
print('\n'.join(texts))
```

## Hardware notes

- Segmentation (ParseNet) runs on **CPU** (configured in `config/pero_ocr.ini`).
- Recognition (GLM-OCR) needs a **GPU** (~8 GB VRAM); it will run on CPU but
  very slowly.

## Acknowledgements

Developed at HiTZ (Basque Center for Language Technology, UPV/EHU).
PeroOCR models courtesy of the [PERO project](https://pero.fit.vutbr.cz/)
(Brno University of Technology). GLM-OCR by [Z.ai](https://huggingface.co/zai-org).

<!-- TODO: add the project's EU funding statement and grant agreement number,
e.g. "Funded by the European Union under Grant Agreement No 101XXXXXX." -->

## License

See [LICENSE](LICENSE). Bundled third-party models keep their upstream licenses.
