# FROM python:3.10-slim

# WORKDIR /app

# # install dependencies + package
# RUN pip install --upgrade pip setuptools wheel \
#  && pip install -r requirements.txt

# # copy source code and pipeline
# COPY src ./src
# COPY pipeline ./pipeline

# # (notebooks & data are local only, not in Docker)
# CMD ["python", "-m", "pipeline.runner"]

FROM public.ecr.aws/lambda/python:3.11

WORKDIR /opt/ml/code

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

ENV PYTHONPATH="/opt/ml/code"

ENTRYPOINT ["python3", "sage_maker_pipeline.py"]
