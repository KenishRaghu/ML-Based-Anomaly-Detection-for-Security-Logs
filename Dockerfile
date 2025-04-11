FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONPATH=/app

# Default: run the AWS S3 scoring pipeline. Override with `docker run ... python src/train_model.py`.
CMD ["python", "aws/s3_pipeline.py"]
