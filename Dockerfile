FROM python:3.12-slim

# ffmpeg re-encodes the result video to H.264 so browsers can play it.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-web.txt ./
RUN pip install --no-cache-dir -r requirements-web.txt

COPY balltracker ./balltracker
ENV MPLBACKEND=Agg JOBS_DIR=/tmp/balltracker-jobs PYTHONUNBUFFERED=1
EXPOSE 8080
CMD ["uvicorn", "balltracker.web.app:app", "--host", "0.0.0.0", "--port", "8080"]
