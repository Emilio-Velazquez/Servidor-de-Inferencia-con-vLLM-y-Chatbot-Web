FROM python:3.12-slim

WORKDIR /app

# instalar dependencias
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# usuario no root
RUN useradd -m -u 1000 appuser

# copiar archivos de aplicacion
COPY app.py .
COPY static/ ./static/

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8080

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
