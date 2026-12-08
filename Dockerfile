# CPU-only image. Build:  docker build -t cad-part-inspector .
# Run on the bundled data: docker run --rm -v "$PWD/results:/app/results" cad-part-inspector
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY . .
ENTRYPOINT ["python", "main.py"]
CMD ["--all", "data"]
