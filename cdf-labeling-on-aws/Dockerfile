# NVIDIA Cosmos Data Factory (CDF) Auto-Labeling job image for AWS Batch.
# Build and push: ./build-cdf-labeling-image.sh
#
# Adds what the AWS Batch entrypoint needs on top of NVIDIA's workflow runner image:
#   - the Docker CLI, because the runner starts every stage with `docker run` (the job mounts the
#     host's /var/run/docker.sock, so stage containers run next to this one on the same instance)
#   - FFmpeg, to convert the AV1 source videos to H.264 (CDF decodes H.264, VP9 and MPEG-4 Part 2)
#   - the AWS CLI v2, to read the episodes and assets from Amazon S3 and write the results back
ARG CDF_TAG=1.1.0
ARG DOCKER_CLI_TAG=27-cli
FROM public.ecr.aws/docker/library/docker:${DOCKER_CLI_TAG} AS docker-cli

FROM nvcr.io/nvidia/cdf-workflow-runner:${CDF_TAG}

USER root
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl unzip ffmpeg jq \
    && ARCH="$(uname -m)" \
    && curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-${ARCH}.zip" -o /tmp/awscliv2.zip \
    && unzip -q /tmp/awscliv2.zip -d /tmp \
    && /tmp/aws/install \
    && rm -rf /tmp/aws /tmp/awscliv2.zip /var/lib/apt/lists/*

COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker

COPY batch-label.sh render_cookbook.py /opt/cdf-labeling-on-aws/
RUN chmod +x /opt/cdf-labeling-on-aws/batch-label.sh \
    && docker --version && ffmpeg -hide_banner -version | head -1 && aws --version \
    && main --help >/dev/null

ENTRYPOINT []
CMD ["/opt/cdf-labeling-on-aws/batch-label.sh"]
