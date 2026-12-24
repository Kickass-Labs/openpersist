FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir '.[server]'
RUN install -d -o nobody /data
USER nobody
CMD ["openpersist-server"]
