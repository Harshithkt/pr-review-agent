# Sandbox image for the PR review agent.
# Build from the repo root:  docker build -t pr-review-agent -f sandbox/Dockerfile .
# Run:                       docker run --rm --env-file .env pr-review-agent --repo <owner>/<repo> --pr <number>
#
# Network is NOT restricted at the Docker level here (Docker's default bridge
# network doesn't support host allowlisting). Enforce the api.anthropic.com /
# api.githubcopilot.com allowlist from config/agent.yaml at the network layer
# of your deployment (e.g. an egress proxy, firewall rules, or your
# container platform's network policy) if you need that guarantee in
# production; this image alone only prevents unrelated processes from running.

FROM python:3.12-slim

WORKDIR /app

RUN groupadd --system agent && useradd --system --gid agent --home-dir /app agent

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY agent.py .
COPY aikart_run.py .
COPY tools/ tools/
COPY prompts/ prompts/
COPY config/ config/

# aiKart's sandbox exchanges JSON through /aikart; the agent user must
# be able to write /aikart/output.json there.
RUN mkdir -p /aikart && chown -R agent:agent /app /aikart
USER agent

ENTRYPOINT ["python", "agent.py"]
