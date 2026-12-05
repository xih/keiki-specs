FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
ENV HF_HOME=/opt/hf PYTHONUNBUFFERED=1
# Bake the model into the image so a cold start never downloads it.
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('HuggingFaceTB/SmolLM2-360M-Instruct', allow_patterns=['*.json','*.safetensors','*.txt'])"
ENV HF_HUB_OFFLINE=1
COPY app.py pipeline.py render.py render_activations.py render_art.py ./
COPY fonts ./fonts
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
