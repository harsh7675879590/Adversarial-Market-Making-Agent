FROM python:3.12.7-slim
ENV PYTHONPATH=/app/src PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "-m", "mm.cli", "demo"]
