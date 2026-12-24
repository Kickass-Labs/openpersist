FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY docs ./docs
COPY skills ./skills
COPY web ./web
RUN pip install --no-cache-dir '.[webrtc]'
RUN install -d -o nobody /data
USER nobody
CMD ["openpersist-server"]
