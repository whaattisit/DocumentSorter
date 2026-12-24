FROM python:3.13-slim

# Tesseract для OCR: русский, казахский, английский
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-rus tesseract-ocr-kaz \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /project

# torch только для процессора, так образ намного меньше
COPY requirements-app.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-app.txt

# скачиваем модель при сборке, чтобы приложение работало без интернета
ENV HF_HOME=/models
RUN python -c "from transformers import AutoModel, AutoTokenizer; \
m='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'; \
AutoTokenizer.from_pretrained(m); AutoModel.from_pretrained(m)"
ENV HF_HUB_OFFLINE=1

COPY config/ config/
COPY scripts/__init__.py scripts/content_extractor.py scripts/
COPY app/ app/
# дообученная модель Балжан (папка models/minilm-file2folder), если её нет, будет только исходная
COPY models/ models/

# папка пользователя подключается сюда
ENV SORT_DIR=/data
EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
