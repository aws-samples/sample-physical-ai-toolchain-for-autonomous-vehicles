# Pins of the NVIDIA NGC (nvcr.io) images (tag + digest). Nothing builds this file: each FROM line is one pin.
# No Dependabot block reads this file: `pai pins outdated --kind image` reports a newer tag or a new digest of each tag.
# stacks/pins.py reads the values (the AS name in upper case is PIN_<name> in pins.env).
# The images of this file are never mirrored to ECR. pytorch (harmonizer_image) is SLA-governed (its NGC page: the
# NVIDIA Software License Agreement and the Product-Specific Terms for NVIDIA AI Products): pulled by digest without
# changes, never built upon, never in an AMI. nvidia/cuda (curator_cuda_base, omnidreams_cuda_base) is under the NVIDIA
# Deep Learning Container License: only the build jobs of this repository build on it, and the images stay in the
# account's private ECR or on the instance that built them. nvidia/base/ubuntu (cds_ngc_base) is the NVIDIA Ubuntu base
# image: its NGC page names no licence and links the sources of its packages. The desktop CDS images build on it and
# stay on the desktop, never pushed. The NuRec images of `pai cache fill --fill nurec` build on NuRec's own run base,
# also on nvidia/base/ubuntu (NUREC_RUN_BASE_DIGEST of pins/pins.toml): private ECR of the account only, never tagged
# for or pushed to another registry, account or region. Before an AMI, `pai desktop image` removes every image of this
# file but nvidia/cuda, the images built on them and the NuRec images (THIRD_PARTY_LICENSES.md). A tag can move to a
# later patch release, so the digest pins the image. Each value is the digest of the manifest (or manifest list) that
# an anonymous nvcr.io token reads.

# --- launch nurec-render: the NGC PyTorch image that upstream NVIDIA Harmonizer builds on
# (nvcr.io/nvidia/pytorch:25.10-py3 in its README). The Python packages of
# scripts/nurec_render/harmonizer-requirements.txt go into a host folder that the container mounts ---
FROM nvcr.io/nvidia/pytorch:25.10-py3@sha256:42263b2424fc237b34c4fc4a91c30d603c57eed36e37d31ff6d9a4f1f801edee AS harmonizer_image

# --- cache fill --fill curator: the nvidia/cuda tag of the Dockerfile of the Cosmos Curator release (CURATOR_REF), and
# its multi-arch index digest. scripts/curator_dockerfile.py sets every FROM to this image and refuses any other image
# (NVIDIA Deep Learning Container License: only the build jobs of this repository build it, and the image stays in the
# account's private ECR) ---
FROM nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS curator_cuda_base

# --- RENDERER=omnidreams and RENDERER=sim-auto of run_alpasim.sh: the base of the OmniDreams renderer image
# (scripts/omnidreams_renderer/Dockerfile) and of the Sim-Auto renderer image (scripts/sim_auto_renderer/Dockerfile).
# The tag is that of FlashDreams' docker/Dockerfile at FLASHDREAMS_GRPC_REF and of AlpaSim's
# src/cosmos3_sim_auto/Dockerfile at ALPASIM_REF, with its multi-arch index digest (NVIDIA Deep Learning Container
# License: the images are built on the AlpaSim instance only and never pushed) ---
FROM nvcr.io/nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04@sha256:4b07e206d7ed971174b9f883bff314ef607f8203077d4ee16f0c7d872a70d950 AS omnidreams_cuda_base

# --- pai-install cds on the desktop: the base of the image builds of the CDS blueprint (NVIDIA's Ubuntu base image) ---
FROM nvcr.io/nvidia/base/ubuntu:22.04_20240212@sha256:2a9f71d82aa4daac444c1b4b74d5d7b01f93eb23662c1236f89d817f083abecd AS cds_ngc_base
