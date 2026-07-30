# Violence Detection - inference/demo image.
# Build:  docker build -t violence-detection .
# Run API:      docker run -p 8000:8000 -v %cd%/models:/app/models violence-detection api
# Run Demo UI:  docker run -p 8501:8501 -v %cd%/models:/app/models violence-detection demo

FROM python:3.12-slim

WORKDIR /app

# OpenCV needs these system libs even in "headless" mode.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir streamlit fastapi "uvicorn[standard]" python-multipart

COPY . .

EXPOSE 8000 8501

ENTRYPOINT ["./docker-entrypoint.sh"]
CMD ["api"]
