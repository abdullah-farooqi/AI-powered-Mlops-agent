FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends git curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /app/requirements.txt
COPY control/requirements.txt /app/control/requirements.txt
RUN pip install --no-cache-dir -r /app/control/requirements.txt
COPY api /app/api
COPY agent /app/agent
COPY deployment /app/deployment
COPY control /app/control
COPY training/__init__.py training/contract.py training/runtime.py /app/training/
RUN useradd -m -u 10001 mlops && mkdir -p /reports && chown -R mlops:mlops /app /reports
USER mlops
EXPOSE 8002
CMD ["uvicorn", "control.main:app", "--host", "0.0.0.0", "--port", "8002"]
