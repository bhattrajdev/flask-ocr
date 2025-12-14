import os

# ---- FIX PADDLEOCR CRASHES ON FEDORA / PYTHON 3.11 ----
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["CPU_NUM"] = "1"
os.environ["FLAGS_allocator_strategy"] = "naive_best_fit"
# --------------------------------------------------------

from flask import Flask, request
from paddleocr import PaddleOCR
import base64, io
from PIL import Image

app = Flask(__name__)

# Initialize PaddleOCR ONCE (heavy op)
ocr = PaddleOCR(use_angle_cls=True, lang='en')

@app.post("/ocr")
def do_ocr():
    img_b64 = request.json["image"]
    img_bytes = base64.b64decode(img_b64)

    # Read the image safely
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img.save("temp_input.png")  # PaddleOCR prefers file paths

    # Run OCR
    results = ocr.ocr("temp_input.png", cls=True)

    extracted = []
    for block in results:
        for line in block:
            extracted.append(line[1][0])

    return {"text": extracted}

app.run(port=5002)
