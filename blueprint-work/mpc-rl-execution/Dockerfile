FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3' \
    && pip install --no-cache-dir '.[test,replay]'
COPY scripts ./scripts
COPY tests ./tests
CMD ["python", "-m", "pytest", "-q"]
