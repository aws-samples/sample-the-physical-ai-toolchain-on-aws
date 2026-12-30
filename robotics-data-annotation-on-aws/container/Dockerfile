# Annotation pipeline container.
# Built in AWS CodeBuild and pushed to ECR (physical-ai/annotation); no local Docker required.
# The same image runs under SageMaker (Processing job) or AWS Batch.
FROM public.ecr.aws/docker/library/python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/app/src

WORKDIR /opt/app

COPY container/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY configs/ ./configs/

# Default: run the pipeline. Override args for SageMaker/Batch job parameters.
ENTRYPOINT ["python", "-m", "annotation.cli"]
CMD ["run", "--dataset", "examples/pick_place", "--providers", "configs/mock.yaml", "--out", "out"]
