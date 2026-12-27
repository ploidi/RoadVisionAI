FROM python:3.12-slim AS base
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

FROM base AS dashboard
COPY requirements-model.txt .
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0 \
    && python -m pip install --no-cache-dir -r requirements-model.txt
COPY roadvision/ roadvision/
USER 65534:65534
EXPOSE 8505
ENTRYPOINT ["python", "-m", "roadvision.dashboard", "--bind", "0.0.0.0"]

FROM base AS audit
COPY roadvision/ roadvision/
USER 65534:65534
ENTRYPOINT ["python", "-m", "roadvision.audit"]
