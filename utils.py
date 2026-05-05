"""
Utilities: image preprocessing and detector wiring for the FastAPI app.
"""

import base64
import json
import logging
import sys
from io import BytesIO
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent / "Leaf Disease"))

try:
    from main import LeafDiseaseDetector
except ImportError as e:
    logger.error("Could not import LeafDiseaseDetector: %s", e)
    raise

_detector: Optional["LeafDiseaseDetector"] = None


def get_detector() -> "LeafDiseaseDetector":
    global _detector
    if _detector is None:
        _detector = LeafDiseaseDetector()
    return _detector


def preprocess_image_bytes(
    image_bytes: bytes,
    max_side: int = 1024,
    jpeg_quality: int = 88,
) -> bytes:
    """
    Decode uploaded bytes, normalize to RGB, downscale very large images for stable vision input.
    """
    if not image_bytes:
        raise ValueError("No image bytes provided")
    try:
        img = Image.open(BytesIO(image_bytes))
        img.load()
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError(f"Invalid or unreadable image: {e}") from e

    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        ratio = max_side / float(max(w, h))
        img = img.resize((int(w * ratio), int(h * ratio)), Image.Resampling.LANCZOS)

    out = BytesIO()
    img.save(out, format="JPEG", quality=jpeg_quality, optimize=True)
    return out.getvalue()


def test_with_base64_data(base64_image_string: str):
    detector = get_detector()
    return detector.analyze_leaf_image_base64(base64_image_string)


def convert_image_to_base64_and_test(image_bytes: bytes):
    processed = preprocess_image_bytes(image_bytes)
    base64_string = base64.b64encode(processed).decode("utf-8")
    logger.debug("Encoded JPEG base64 length=%s", len(base64_string))
    return test_with_base64_data(base64_string)


def main():
    image_path = Path("Media") / "brown-spot-4 (1).jpg"
    if not image_path.is_file():
        print(json.dumps({"error": f"Missing sample image: {image_path}"}))
        return
    data = image_path.read_bytes()
    result = convert_image_to_base64_and_test(data)
    if result:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
