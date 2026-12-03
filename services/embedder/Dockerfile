FROM python:3.11-slim
WORKDIR /app

# CPU-only PyTorch, then the rest
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir "transformers>=4.44,<5" opencv-python-headless numpy pillow \
    fastapi "uvicorn[standard]" "psycopg[binary]" pgvector boto3 pydantic

# download the pretrained weights at build time: the first request is not a download
RUN python -c "from transformers import XCLIPModel, XCLIPProcessor; m='microsoft/xclip-base-patch32'; XCLIPProcessor.from_pretrained(m); XCLIPModel.from_pretrained(m)"

COPY app.py .
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
