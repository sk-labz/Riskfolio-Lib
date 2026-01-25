FROM python:3.11-slim

WORKDIR /app

COPY dashboard/backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY riskfolio/src/ /app/riskfolio_src/
COPY dashboard/backend/app/ /app/app/

ENV PYTHONPATH=/app
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
