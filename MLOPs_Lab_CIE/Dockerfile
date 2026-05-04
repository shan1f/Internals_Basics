FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/predict_cli.py src/
COPY models/best_model.pkl models/

ENTRYPOINT ["python", "src/predict_cli.py"]
