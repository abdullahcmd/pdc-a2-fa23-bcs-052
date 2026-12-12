FROM python:3.11-slim

WORKDIR /app

# CPU-only PyTorch keeps the image (and the 2 GB VM) small; inference only.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# model.pt + metrics.json come from the Kaggle run (Jenkins puts them in the build context)
COPY app/main.py /app/main.py
COPY model.pt metrics.json /app/

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
