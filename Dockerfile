FROM python:3.14-slim
WORKDIR /rag-assistant
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ./app/ ./app/
EXPOSE 8000
ENV HF_HOME=./hf_cache/
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]