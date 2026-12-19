FROM python:3.10-slim

WORKDIR /app

# Avoids a protobuf/TensorFlow version clash between TF 2.11 (needs protobuf
# <3.20) and Streamlit 1.23 (needs protobuf >=3.20) by using the pure-Python
# protobuf implementation instead of pinning an incompatible version.
ENV PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/app.py .
COPY app/best_model.h5 .

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
