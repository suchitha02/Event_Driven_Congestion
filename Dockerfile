FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-train models at build time if data is present
RUN if [ -f data/events.csv ]; then \
      python models/train_forecast_model.py && \
      python -c "import sys; sys.path.insert(0,'.'); from models.post_event_learning import run_post_event_pipeline; run_post_event_pipeline('data/events.csv')"; \
    fi

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
