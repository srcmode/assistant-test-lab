# A CI-friendly image: run the lab against a target, get a JUnit file and an exit code.
FROM python:3.12-slim

WORKDIR /lab
COPY pyproject.toml README.md ./
COPY src ./src
COPY datasets ./datasets
COPY examples ./examples
RUN pip install --no-cache-dir -e .

# Fail the container if a critical failure is found: the exit code is the contract.
ENTRYPOINT ["atlab"]
CMD ["run", "--dataset", "datasets", "--junit", "/lab/junit.xml", "--json", "/lab/report.json"]
