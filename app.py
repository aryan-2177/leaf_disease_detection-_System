import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from utils import convert_image_to_base64_and_test

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))

app = FastAPI(title="Leaf Disease Detection API", version="1.1.0")


@app.post("/disease-detection-file")
async def disease_detection_file(file: UploadFile = File(...)):
    """
    Accepts multipart/form-data with an image file (JPEG/PNG/WebP, etc. supported by Pillow).
    """
    try:
        logger.info("Received image file for disease detection: %s", file.filename)
        contents = await file.read()
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File too large (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)",
            )
        result = convert_image_to_base64_and_test(contents)
        if result is None:
            raise HTTPException(status_code=500, detail="Failed to process image file")
        logger.info("Disease detection completed")
        return JSONResponse(content=result)
    except HTTPException:
        raise
    except ValueError as e:
        logger.warning("Bad request: %s", e)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Error in disease detection")
        raise HTTPException(status_code=500, detail="Internal server error") from e


@app.get("/")
async def root():
    return {
        "message": "Leaf Disease Detection API",
        "version": "1.1.0",
        "endpoints": {
            "disease_detection_file": "/disease-detection-file (POST, multipart file)",
        },
    }


@app.get("/health")
async def health():
    return {"status": "ok"}
