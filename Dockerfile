FROM python:3.10-slim

WORKDIR /app

# Avoids a protobuf/TensorFlow version clash between TF 2.11 (needs protobuf
# <3.20) and Streamlit 1.23 (needs protobuf >=3.20) by using the pure-Python
# protobuf implementation instead of pinning an incompatible version.
ENV PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY app/requirements.txt app/requirements-streamlit.txt ./
# Installed in two passes: TensorFlow (needs protobuf<3.20) and Streamlit
# (needs protobuf>=3.20) have directly conflicting requirements, so a single
# combined "pip install" fails to resolve. Installing sequentially lets pip
# simply upgrade protobuf for Streamlit afterward; the pure-Python protobuf
# implementation (set above) avoids the resulting runtime incompatibility.
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir -r requirements-streamlit.txt

COPY app/app.py .
COPY app/best_model.h5 .

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
