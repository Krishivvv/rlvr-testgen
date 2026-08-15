# Execution image for untrusted, model-generated test code.
#
# Built once and reused for every invocation - rebuilding per call is a ~100x
# slowdown that makes RL training infeasible. See SandboxExecutor.ensure_image.
#
# There is no network at runtime (--network=none), so every dependency the
# generated tests could need must be baked in here.

FROM python:3.11-slim

# Pinned for reproducibility: the mutation score of a test suite must not shift
# because a base image floated to a new pytest.
RUN pip install --no-cache-dir --disable-pip-version-check \
    "pytest==9.1.1" \
    "coverage[toml]==7.13.1"

# Non-root, high uid so it cannot collide with a host user in any bind mount.
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin sandbox \
    && mkdir -p /sandbox \
    && chown root:root /sandbox \
    && chmod 555 /sandbox

# The root filesystem is mounted read-only at runtime and /tmp is the only
# writable location, so every path Python might write to is redirected there.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPYCACHEPREFIX=/tmp/pycache \
    HOME=/tmp \
    TMPDIR=/tmp \
    XDG_CACHE_HOME=/tmp

USER sandbox
WORKDIR /sandbox

# Overridden on every call. Present only so a bare `docker run` of this image
# is inert rather than surprising.
CMD ["python", "-c", "print('rlvr-testgen sandbox image')"]
