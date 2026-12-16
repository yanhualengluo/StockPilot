FROM node:24-slim AS ui
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /usr/local/bin/
WORKDIR /app
ENV PYTHONUNBUFFERED=1 UV_LINK_MODE=copy STOCKPILOT_HOME=/tmp/stockpilot
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY --from=ui /app/src/stockpilot/static ./src/stockpilot/static
RUN uv sync --frozen --no-dev --no-editable
ARG INSTALL_RAG=false
RUN if [ "$INSTALL_RAG" = true ]; then \
      uv sync --frozen --no-dev --no-editable --extra rag && \
      uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 && \
      uv pip install 'transformers>=4.53,<5' sentencepiece; \
    fi
RUN useradd --create-home --uid 10001 stockpilot
USER stockpilot
CMD ["/app/.venv/bin/uvicorn","stockpilot.api:app","--host","0.0.0.0","--port","8098"]
