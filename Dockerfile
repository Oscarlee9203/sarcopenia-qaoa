# Minimal reproducible CPU environment (proposal deliverable §7).
# For the DGX B200 GPU stack, start FROM an NVIDIA CUDA-Q base image instead
# and add cuda-quantum / cuquantum-python.
FROM python:3.11-slim

WORKDIR /app
COPY . /app

RUN pip install --no-cache-dir -e ".[ml,dev]"

CMD ["python", "examples/run_demo.py"]
