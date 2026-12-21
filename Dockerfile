FROM python:3.12-slim

WORKDIR /workspace/biotwinbench

COPY pyproject.toml LICENSE README.md ./
COPY biotwinbench ./biotwinbench
COPY spec ./spec
COPY benchmarks ./benchmarks
COPY tests ./tests

RUN pip install --no-cache-dir -e ".[dev]"

ENTRYPOINT ["biotwinbench"]
CMD ["check-all"]
