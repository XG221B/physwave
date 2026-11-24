# Build from repository root D:\physwave_paper:
#   docker build -f submission_ncs/CodeOcean_Capsule_Ready/Dockerfile -t physwave:0.1.0 .
FROM python:3.12-slim

WORKDIR /capsule
COPY pyproject.toml README.md LICENSE /capsule/
COPY src /capsule/src
COPY tests /capsule/tests
COPY scripts /capsule/scripts
COPY figures /capsule/figures
COPY frontend /capsule/frontend
COPY submission_ncs/CodeOcean_Capsule_Ready/requirements.txt /capsule/requirements.txt
COPY submission_ncs/CodeOcean_Capsule_Ready/run_reproduce.sh /capsule/run_reproduce.sh

RUN mkdir -p /capsule/results /capsule/figures \
 && pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r /capsule/requirements.txt \
 && pip install --no-cache-dir --no-deps -e /capsule \
 && chmod +x /capsule/run_reproduce.sh

CMD ["/capsule/run_reproduce.sh"]
