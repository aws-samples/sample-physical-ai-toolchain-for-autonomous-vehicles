# Build-time ffmpeg layer (§15.1 R7).
# CDK BundlingOptions builds this Dockerfile and copies /asset-output/ into the layer asset.
# Uses johnvansickle.com static build — widely used, provides a single static ARM64 binary.
# Alternative: `dnf install -y ffmpeg` from AL2023 repos if this URL becomes unavailable.
FROM --platform=linux/arm64 public.ecr.aws/amazonlinux/amazonlinux:2023 AS builder
RUN dnf install -y tar xz && \
    curl -L https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-arm64-static.tar.xz -o /tmp/ffmpeg.tar.xz && \
    mkdir -p /build && \
    tar -xf /tmp/ffmpeg.tar.xz -C /build --strip-components=1

FROM scratch
COPY --from=builder /build/ffmpeg /asset-output/bin/ffmpeg
