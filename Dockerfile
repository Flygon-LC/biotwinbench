FROM python:3.12-slim

LABEL org.opencontainers.image.title="BioTwinBench"
LABEL org.opencontainers.image.description="Language-agnostic containerized reference grader, simulators, and multiformat exporters for BioTwinBench"
LABEL org.opencontainers.image.source="https://github.com/Flygon-LC/biotwinbench"
LABEL org.opencontainers.image.licenses="Apache-2.0"

WORKDIR /app
COPY pyproject.toml setup.py README.md LICENSE ./
COPY biotwinbench ./biotwinbench
COPY spec ./spec
COPY benchmarks ./benchmarks

RUN pip install --no-cache-dir .

ENTRYPOINT ["biotwinbench"]
CMD ["list"]
