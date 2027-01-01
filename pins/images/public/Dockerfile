# Pins of the images from public registries (tag + multi-arch index digest). Nothing builds this file: each FROM line
# is one pin, and Dependabot (docker) reads the FROM lines and updates the tags and digests. stacks/pins.py reads the
# values (the AS name in upper case is PIN_<name> in pins.env). The tag stays before the digest as a label
# (image:tag@sha256:…).

# --- Base images (Public ECR, to avoid the Docker Hub rate limits) ---
# The images of the PhysicalAiAutoIngest Fargate / Batch jobs, of the search runtime and of the scenario preview image
# (scripts/scenario/Dockerfile; multi-arch index digest). 3.12, not 3.14: the torch of pins/pip/torch and of the
# search runtime lock has no cp314 wheel
FROM public.ecr.aws/docker/library/python:3.12-slim@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b AS python_312_slim
# The GPU Batch job container (scripts/batch_shim.sh) and the esmini build of scripts/openscenario.sh (ESMINI_BASE) and
# of the scenario preview image
FROM public.ecr.aws/ubuntu/ubuntu:22.04@sha256:bea3e9ce454d8bbd1fc005efd77dd06e9ac3bcdeceb3efd9d2e0c7d6fc1a11e7 AS ubuntu_2204

# --- Images that the runners pull ---
# scripts/run_nurec.sh HARVEST=1 (Asset Harvester): the PyTorch devel image from Docker Hub with torch 2.10 + CUDA 12.8,
# the same as the upstream setup.sh
FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-devel@sha256:b574d4ccf6d8856a5d87dcadc667aa4f95dc18d337ef3a28d02b7b01897d7081 AS ah_image
# The BuildKit daemon that a docker buildx builder with the docker-container driver runs (cache_fill.sh, run_alpasim.sh
# and run_curate.sh read it with buildkit_image in scripts/cache.sh). The buildx default is
# moby/buildkit:buildx-stable-1, a moving tag on Docker Hub.
FROM moby/buildkit:v0.33.1@sha256:cec9f139f45e93c5c69c60f8b07cfad9f43f4ef6b6a6cd917527fea5ff2e3dea AS buildkit_image
# `pai cache fill --fill nurec`: the build dependencies of NuRec at NUREC_SRC_REF (pins/pins.toml; the tag is that
# release's YY.MM): the archives, wheels, model files and run base under /opt/nvidia/nurec-build-deps. The fill builds
# NuRec's dev image FROM it (deps/docker/Dockerfile-dev.build). linux/amd64 only: the digest of its image manifest
FROM ghcr.io/nvidia/nurec/nurec_dev_deps:26.10@sha256:c5f9bf6f5a4c36e99bc8303084b2f8aaaec0f26f6edb5f95289367de3b3384d9 AS nurec_dev_deps

# --- pai-install cds on the desktop (the compose of the CDS blueprint; the tags of the CDS_COMMIT version) ---
FROM milvusdb/milvus:v2.4.4-gpu@sha256:73abc9a7d02a7598d99171751562deea9b8b73e021516bafd99cacb0262ccd0e AS cds_milvus
FROM quay.io/coreos/etcd:v3.5.5@sha256:89b6debd43502d1088f3e02f39442fd3e951aa52bee846ed601cf4477114b89e AS cds_etcd
FROM localstack/localstack:4.7@sha256:12253acd9676770e9bd31cbfcf17c5ca6fd7fb5c0c62f3c46dd701f20304260c AS cds_localstack
# The pai-proxy of CDS and the traefik of CVAT (the same digest)
FROM traefik:v3.6@sha256:31267173a15b4944e797a76ffd9c419707c8d8b32fe5b610f80cd0cfa05f372d AS traefik

# --- pai-install cvat on the desktop (the tags of CVAT_VERSION) ---
FROM cvat/server:v2.83.0@sha256:eb86a2f59786c7887b6b1f529852d0af125f536ed3891cc19a7b57bd532b8522 AS cvat_server
FROM cvat/ui:v2.83.0@sha256:5129eaa98b23cf023d2b23af8e12d8e2a2f85b87e771360cc9ceaab56ff57011 AS cvat_ui
FROM postgres:15-alpine@sha256:9b8a3e9df409af98166c2faa940273f65a7a09fe4d5639c12027106aaaf3f8c1 AS cvat_postgres
FROM redis:7.2.11-alpine@sha256:1a34bdba051ecd8a58ec8a3cc460acef697a1605e918149cc53d920673c1a0a7 AS cvat_redis
FROM apache/kvrocks:2.15.0@sha256:0192707bd335ad546d8ec7826b1553b674fff27d6cea4195e22c0f1adbdbea40 AS cvat_kvrocks
FROM openpolicyagent/opa:1.12.2@sha256:b1400dba9c2356292d8229cbceddcd95158c7d2a8e1f53947ae3bd8e70478b61 AS cvat_opa
