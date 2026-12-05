# Fulcrum — causal digital twin
#
# Targets Hugging Face Spaces (Docker SDK) but is a plain container and
# runs anywhere. Two things are deliberate:
#
#  1. The twins are built during the image build, not at boot. Structure
#     learning costs 60-140s per scenario; doing it here means the
#     container starts serving a ready dashboard in about two seconds.
#  2. A single worker. Fitted twins live in process memory, so a second
#     worker would hold a separate cache and answer progress polls for a
#     build it knows nothing about.

FROM python:3.11-slim

# HF Spaces runs containers as uid 1000 and only that user's home is
# reliably writable, so everything lives under it.
RUN useradd -m -u 1000 user
# PYTHONPATH is set explicitly because uvicorn is a console script and the
# working directory is not guaranteed to be on sys.path.
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONPATH=/home/user/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    FULCRUM_CACHE_DIR=/home/user/app/.cache \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

# Create the workdir explicitly and hand it to `user`. Letting WORKDIR
# create it would leave it owned by root, and the unprivileged user could
# then not write the twin cache into it.
RUN mkdir -p /home/user/app && chown -R user:user /home/user
WORKDIR /home/user/app

# Dependencies first: this layer is the slow one and rarely changes.
COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user fulcrum/ ./fulcrum/
COPY --chown=user:user scripts/ ./scripts/
COPY --chown=user:user pyproject.toml README.md ./

# Belt and braces: anything COPY created is user-owned, and so is the
# cache directory the next step writes into.
RUN chown -R user:user /home/user/app
USER user

# Bake the fitted twins into the image. Takes a few minutes; saves every
# visitor from a cold build.
RUN python scripts/prebuild_twins.py

# HF Spaces expects 7860 by default; honour $PORT when the host sets one.
ENV PORT=7860
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT','7860') + '/health')"

CMD ["sh", "-c", "exec uvicorn fulcrum.api.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --timeout-keep-alive 75"]
