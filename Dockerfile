# The demo app as a container image, run on Amazon ECS Express Mode by infra/app.yaml.
# `make app-deploy` builds it in AWS CodeBuild, so you do not need Docker. With Docker you can
# also run it locally:  docker build -t fraud-demo . && docker run -p 8501:8501 fraud-demo
FROM public.ecr.aws/docker/library/python:3.12-slim

# XGBoost needs the OpenMP runtime, which the slim image does not include.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv

# Packages first, so a code change does not reinstall them.
COPY app/requirements.txt app/requirements.txt
RUN pip install -r app/requirements.txt

# Only what the app needs: its code and built-in model, the shared feature code, the helpers that
# live mode uses, and the architecture diagram.
COPY .streamlit .streamlit
COPY app app
COPY src/__init__.py src/config.py src/
COPY src/ml/features.py src/ml/
COPY scripts/__init__.py scripts/generate_data.py scripts/api_client.py scripts/
COPY docs/architecture.png docs/

RUN useradd --create-home --uid 1000 appuser
USER appuser

EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
