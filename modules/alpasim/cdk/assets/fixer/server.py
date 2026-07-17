#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fixer gRPC server — wraps NVIDIA Fixer model as a sidecar service.

Usage:
    python server.py --model /models/pretrained/pretrained_fixer.pkl \
                     --port 50060 --gpu 3 --timestep 250

The server loads the Fixer model once, warms it up, then serves fix_image
and fix_images_batch RPCs. Designed to run in a Docker container alongside
AlpaSim services.
"""

import argparse
import asyncio
import io
import logging
import time
from concurrent import futures

import grpc
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# Fixer model imports (from /work/src/ inside the container)
import sys
sys.path.insert(0, "/work/src")
from pix2pix_turbo_nocond_cosmos_base_faster_tokenizer import Pix2Pix_Turbo

# Generated proto stubs
import fixer_pb2
import fixer_pb2_grpc

logger = logging.getLogger("fixer-server")

# Fixer native resolution
FIXER_H = 576
FIXER_W = 1024


class FixerModel:
    """Wraps the Fixer Pix2Pix_Turbo model with pre/post processing."""

    def __init__(self, model_path: str, timestep: int, gpu_id: int, compile_model: bool = True):
        self.gpu_id = gpu_id
        self.timestep = timestep
        self.device = torch.device(f"cuda:{gpu_id}")
        self.dtype = torch.bfloat16

        logger.info(f"Loading Fixer model from {model_path} on GPU {gpu_id}...")
        torch.cuda.set_device(self.device)

        self.model = Pix2Pix_Turbo(
            pretrained_path=model_path,
            timestep=timestep,
            vae_skip_connection=False,
            batch_size=1,
        ).to(device=self.device, dtype=self.dtype)

        if compile_model:
            logger.info("Compiling model with torch.compile...")
            self.model = torch.compile(self.model)

        self._warmup()
        self.ready = True
        logger.info("Fixer model ready.")

    def _warmup(self, n: int = 10):
        """Run dummy inference to trigger JIT compilation."""
        logger.info(f"Warming up with {n} iterations...")
        dummy = torch.randn(1, 3, FIXER_H, FIXER_W, device=self.device, dtype=self.dtype)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=self.dtype):
            for _ in range(n):
                self.model(dummy)
        torch.cuda.synchronize(self.device)
        logger.info("Warmup complete.")

    def fix_single(self, image_bytes: bytes, image_format: str = "PNG") -> tuple[bytes, float]:
        """Fix a single image. Returns (fixed_bytes, inference_time_ms)."""
        # Decode
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        orig_size = pil_image.size  # (W, H)

        # Resize to Fixer resolution
        pil_resized = pil_image.resize((FIXER_W, FIXER_H), Image.BILINEAR)

        # To tensor: [0,1] → [-1,1]
        tensor = transforms.ToTensor()(pil_resized)
        tensor = transforms.Normalize([0.5], [0.5])(tensor)
        tensor = tensor.unsqueeze(0).to(device=self.device, dtype=self.dtype)

        # Inference
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=self.dtype):
            output = self.model(tensor)
        torch.cuda.synchronize(self.device)
        inference_ms = (time.perf_counter() - t0) * 1000

        # Post-process: [-1,1] → [0,1] → PIL → resize back → encode
        output = output.float()[0].cpu() * 0.5 + 0.5
        output = torch.clamp(output, 0.0, 1.0)
        output_pil = transforms.ToPILImage()(output)
        output_pil = output_pil.resize(orig_size, Image.BILINEAR)

        # Encode to same format
        buf = io.BytesIO()
        fmt = image_format.upper()
        if fmt == "JPEG":
            output_pil.save(buf, format="JPEG", quality=95)
        else:
            output_pil.save(buf, format="PNG")
        return buf.getvalue(), inference_ms

    def fix_batch(self, images: list[tuple[bytes, str]]) -> list[tuple[bytes, float]]:
        """Fix a batch of images. Falls back to sequential for simplicity.

        Batched tensor inference is possible but requires all images to be
        the same resolution (they are after resize to FIXER_W×FIXER_H).
        For now, sequential is simpler and correctness-first.
        """
        # TODO: implement true batched inference for throughput
        # All images resize to FIXER_W×FIXER_H so batching is straightforward
        return [self.fix_single(img_bytes, fmt) for img_bytes, fmt in images]


class FixerServicer(fixer_pb2_grpc.FixerServiceServicer):
    """gRPC servicer that delegates to FixerModel."""

    def __init__(self, model: FixerModel):
        self.model = model

    async def fix_image(self, request, context):
        if not self.model.ready:
            context.set_code(grpc.StatusCode.UNAVAILABLE)
            context.set_details("Model not ready")
            return fixer_pb2.FixImageResponse()

        try:
            fixed_bytes, inference_ms = self.model.fix_single(
                request.image_bytes,
                request.image_format or "PNG",
            )
            return fixer_pb2.FixImageResponse(
                image_bytes=fixed_bytes,
                inference_time_ms=inference_ms,
            )
        except Exception as e:
            logger.exception("fix_image failed")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return fixer_pb2.FixImageResponse()

    async def fix_images_batch(self, request, context):
        if not self.model.ready:
            context.set_code(grpc.StatusCode.UNAVAILABLE)
            context.set_details("Model not ready")
            return fixer_pb2.FixImageBatchResponse()

        try:
            images = [(img.image_bytes, img.image_format or "PNG") for img in request.images]
            results = self.model.fix_batch(images)

            responses = []
            total_ms = 0.0
            for fixed_bytes, inference_ms in results:
                responses.append(fixer_pb2.FixImageResponse(
                    image_bytes=fixed_bytes,
                    inference_time_ms=inference_ms,
                ))
                total_ms += inference_ms

            return fixer_pb2.FixImageBatchResponse(
                images=responses,
                total_inference_time_ms=total_ms,
            )
        except Exception as e:
            logger.exception("fix_images_batch failed")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return fixer_pb2.FixImageBatchResponse()

    async def health_check(self, request, context):
        status = "loaded" if self.model.ready else "warming_up"
        return fixer_pb2.HealthCheckResponse(
            ready=self.model.ready,
            model_status=status,
            gpu_id=self.model.gpu_id,
        )


async def serve(args):
    model = FixerModel(
        model_path=args.model,
        timestep=args.timestep,
        gpu_id=args.gpu,
        compile_model=not args.no_compile,
    )

    server = grpc.aio.server(
        futures.ThreadPoolExecutor(max_workers=4),
        options=[
            ("grpc.max_send_message_length", 50 * 1024 * 1024),   # 50MB
            ("grpc.max_receive_message_length", 50 * 1024 * 1024),
        ],
    )
    fixer_pb2_grpc.add_FixerServiceServicer_to_server(FixerServicer(model), server)
    server.add_insecure_port(f"0.0.0.0:{args.port}")

    logger.info(f"Fixer gRPC server listening on port {args.port} (GPU {args.gpu})")
    await server.start()
    await server.wait_for_termination()


def main():
    parser = argparse.ArgumentParser(description="Fixer gRPC server")
    parser.add_argument("--model", required=True, help="Path to pretrained Fixer .pkl")
    parser.add_argument("--port", type=int, default=50060, help="gRPC port")
    parser.add_argument("--gpu", type=int, default=3, help="GPU device index")
    parser.add_argument("--timestep", type=int, default=250, help="Diffusion timestep")
    parser.add_argument("--no-compile", action="store_true", help="Skip torch.compile")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(name)s][%(levelname)s] %(message)s",
    )
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
