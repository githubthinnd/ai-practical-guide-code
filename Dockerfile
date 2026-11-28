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
# torch: PyPI's Linux wheel pulls several GB of CUDA libraries
# (the first build ran out of disk). Install the CPU wheel
# first, version read from pyproject.toml; the next step then
# finds torch already satisfied.
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    "$(python -c "import tomllib as t; \
d = t.load(open('pyproject.toml', 'rb')); \
d = d['project']['optional-dependencies']['dl']; \
print(next(x for x in d if 'torch' in x))")"
RUN mkdir aiguide && touch aiguide/__init__.py \
 && pip install --no-cache-dir ".[ml,data,dl,dev]" \
 && pip uninstall -y aiguide
# The code itself comes from the repository mounted at /work.
CMD ["python", "tools/run_tests.py"]
