"""
Usage (from the repository root):
    python -m src.batch_ocr <input_dir> [-o OUTPUT_DIR] [--overwrite] [--no-crops] [--dpi 150]
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

from PIL import Image

from . import RESULTS_DIR
from .segmentation import PeroSegmenter
from .recognition import Recognizer

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.pdf'}


def load_pages(path, dpi):
    """Yield every page of a PDF, or the single image, as RGB PIL images."""
    if path.suffix.lower() == '.pdf':
        import fitz
        doc = fitz.open(str(path))
        for page in doc:
            pix = page.get_pixmap(dpi=dpi)
            yield Image.frombytes('RGB', [pix.width, pix.height], pix.samples)
    else:
        yield Image.open(path).convert('RGB')


def process_image(path, out_dir, segmenter, recognizer, dpi, save_crops):
    pages = []
    page_texts = []
    for page_no, im in enumerate(load_pages(path, dpi), 1):
        segs = segmenter.segment(im)
        crops = [c for c, _ in segs]
        bboxes = [b for _, b in segs]
        texts = recognizer.recognize(crops) if crops else []

        if save_crops and crops:
            crops_dir = out_dir / 'lines'
            crops_dir.mkdir(parents=True, exist_ok=True)
            for i, crop in enumerate(crops):
                crop.save(crops_dir / f'page_{page_no:03d}_line_{i:04d}.png')

        pages.append({
            'page': page_no,
            'image_size': [im.width, im.height],
            'lines': [{'text': t, 'bbox': b} for t, b in zip(texts, bboxes)],
        })
        page_texts.append('\n'.join(texts))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'transcription.txt').write_text('\n\n'.join(page_texts), encoding='utf-8')
    (out_dir / 'result.json').write_text(
        json.dumps({
            'filename': path.name,
            'segmentor': 'pero_ocr',
            'recognizer': recognizer.model_id,
            'n_pages': len(pages),
            'n_lines': sum(len(p['lines']) for p in pages),
            'pages': pages,
        }, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    return sum(len(p['lines']) for p in pages)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input_dir', type=Path, help='Directory containing jpg/png/pdf files')
    ap.add_argument('-o', '--output', type=Path, default=None,
                    help='Output directory (default: <repo>/results/<input_dir name>)')
    ap.add_argument('--glm-model', default=None,
                    help='GLM model path or HF id (default: bundled models/glm-ocr)')
    ap.add_argument('--batch-size', type=int, default=16,
                    help='Number of line crops per GLM generate() call (default 16)')
    ap.add_argument('--overwrite', action='store_true',
                    help='Re-process images that already have a result.json')
    ap.add_argument('--no-crops', action='store_true',
                    help='Do not save the cropped line images')
    ap.add_argument('--dpi', type=int, default=150, help='Rendering DPI for PDFs (default 150)')
    args = ap.parse_args()

    input_dir = args.input_dir.resolve()
    if not input_dir.is_dir():
        sys.exit(f'Not a directory: {input_dir}')

    images = sorted(p for p in input_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images:
        sys.exit(f'No images ({", ".join(sorted(IMAGE_EXTS))}) found in {input_dir}')

    output_dir = args.output or RESULTS_DIR / input_dir.name
    print(f'{len(images)} image(s) in {input_dir}')
    print(f'Results -> {output_dir}\n')

    print('Loading models...', flush=True)
    segmenter = PeroSegmenter()
    recognizer = Recognizer(args.glm_model, batch_size=args.batch_size)

    processed, skipped, errors = 0, 0, []
    for i, img_path in enumerate(images, 1):
        out_dir = output_dir / img_path.stem
        if not args.overwrite and (out_dir / 'result.json').exists():
            print(f'[{i}/{len(images)}] {img_path.name}: skipped (already processed)')
            skipped += 1
            continue
        print(f'[{i}/{len(images)}] {img_path.name}: processing...', flush=True)
        try:
            n_lines = process_image(img_path, out_dir, segmenter, recognizer,
                                    args.dpi, not args.no_crops)
            print(f'[{i}/{len(images)}] {img_path.name}: done ({n_lines} lines)')
            processed += 1
        except Exception as e:
            print(f'[{i}/{len(images)}] {img_path.name}: ERROR: {e}')
            traceback.print_exc()
            errors.append(img_path.name)

    print('\n' + '=' * 60)
    print(f'Processed: {processed}   Skipped: {skipped}   Errors: {len(errors)}')
    if errors:
        print('Failed images:')
        for name in errors:
            print(f'  {name}')
        sys.exit(1)


if __name__ == '__main__':
    main()
