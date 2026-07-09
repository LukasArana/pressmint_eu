import configparser
import os

import numpy as np
from PIL import Image

from . import PERO_CONFIG, PROJECT_ROOT


def _bbox_from_points(pts, fallback_w, fallback_h):
    pts = np.array(pts)
    if pts.ndim == 2 and pts.shape[1] == 2:
        return [int(pts[:, 0].min()), int(pts[:, 1].min()),
                int(pts[:, 0].max()), int(pts[:, 1].max())]
    return [0, 0, fallback_w, fallback_h]


class PeroSegmenter:
    """Wraps a PeroOCR PageParser built once and reused across pages."""

    def __init__(self, config_path=PERO_CONFIG):
        from pero_ocr.document_ocr.page_parser import PageParser
        config = configparser.ConfigParser()
        if not config.read(config_path):
            raise FileNotFoundError(f'PeroOCR config not found: {config_path}')
        # Relative MODEL_PATH / OCR_JSON entries resolve against the repo root.
        self._parser = PageParser(config, config_path=str(PROJECT_ROOT))

    def segment(self, im):
        """Segment an RGB PIL image into lines.

        Returns a list of (crop, bbox) tuples: crop is an RGB PIL image of the
        line, bbox is [x_min, y_min, x_max, y_max] in page coordinates, in
        reading order.
        """
        from pero_ocr.core.layout import PageLayout
        im_bgr = np.array(im)[:, :, ::-1]  # RGB -> BGR (PeroOCR uses OpenCV convention)
        layout = PageLayout(id='page', page_size=(im_bgr.shape[0], im_bgr.shape[1]))
        layout = self._parser.process_page(im_bgr, layout)
        result = []
        for region in layout.regions:
            for line in region.lines:
                if line.crop is None:
                    continue
                crop = Image.fromarray(line.crop.astype(np.uint8)[:, :, ::-1])  # BGR -> RGB
                pts = line.polygon if line.polygon is not None else getattr(line, 'baseline', None)
                bbox = (_bbox_from_points(pts, im.width, im.height)
                        if pts is not None else [0, 0, im.width, im.height])
                result.append((crop, bbox))
        return result
