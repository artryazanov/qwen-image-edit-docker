FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3-pip python3-dev git libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Update pip and install libraries for Qwen (including bitsandbytes for 8-bit quantization)
RUN pip3 install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
RUN pip3 install --no-cache-dir git+https://github.com/huggingface/diffusers.git transformers accelerate bitsandbytes gradio

# Startup script
COPY app.py .

EXPOSE 7860

CMD ["python3", "app.py"]
