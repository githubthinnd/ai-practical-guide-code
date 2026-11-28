# Test environment for the book's code (Appendix A).
# Build (repo root):  docker build -t aiguide code
# Run   (repo root):  docker run --rm -v "$PWD":/work -w /work aiguide
FROM python:3.14.8-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/* \
 && git config --system --add safe.directory '*'
WORKDIR /opt/aiguide
# Only pyproject.toml enters the image: the pinned libraries form
# one layer that changes only when a version changes.
COPY pyproject.toml ./
RUN mkdir aiguide && touch aiguide/__init__.py \
 && pip install --no-cache-dir ".[ml,data,dl,dev]" \
 && pip uninstall -y aiguide
# The code itself comes from the repository mounted at /work.
CMD ["python", "tools/run_tests.py"]
