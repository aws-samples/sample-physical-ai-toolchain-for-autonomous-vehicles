FROM public.ecr.aws/docker/library/python:3.10-slim

RUN apt-get update && apt-get install -y \
    ffmpeg \
    curl \
    unzip \
    && rm -rf /var/lib/apt/lists/*

# Install AWS CLI v2
RUN curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o /tmp/awscliv2.zip \
    && unzip -q /tmp/awscliv2.zip -d /tmp && /tmp/aws/install \
    && rm -rf /tmp/aws /tmp/awscliv2.zip

COPY concat_entrypoint.sh /app/concat_entrypoint.sh
RUN chmod +x /app/concat_entrypoint.sh

WORKDIR /app

ENTRYPOINT ["/app/concat_entrypoint.sh"]
