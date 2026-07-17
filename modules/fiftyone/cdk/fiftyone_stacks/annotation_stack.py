"""AnnotationStack — Lambda + SFN for rendering 7-camera annotation videos.

Deploys:
- Lambda function: annotation-render-video (draws bboxes on frames, encodes mp4)
- Lambda layers: ffmpeg (ARM64 static binary), Pillow
- Step Functions state machine with Map (7 parallel camera renders)
- IAM roles for Lambda and SFN

Architecture:
  Trigger (FiftyOne operator / CLI) →
    SFN fan-out → 7× render-video Lambda (parallel) →
    Each: download frames + annotations → draw bboxes → ffmpeg → upload mp4

SSM published:
- /idp/fiftyone/annotation-sfn-arn — state machine ARN for plugin trigger
"""
from __future__ import annotations

import json
import logging
import os
import shlex
import subprocess
import sys

import jsii
import aws_cdk as cdk
import aws_cdk.aws_iam as iam
import aws_cdk.aws_lambda as lambda_
import aws_cdk.aws_stepfunctions as sfn
from constructs import Construct

sys.path.insert(0, str((lambda p: p.parent.parent.parent.parent / "shared")(
    __import__("pathlib").Path(__file__).resolve())))
from idp_constructs.ssm_registry import SSMRegistry
from idp_constructs.tags import Tags


_log = logging.getLogger(__name__)


@jsii.implements(cdk.ILocalBundling)
class _LocalBundling:
    """Local bundling fallback — avoids Docker when possible."""

    def __init__(self, commands: list[str]):
        self._commands = commands

    def try_bundle(self, output_dir: str, *, image: cdk.DockerImage, **kwargs) -> bool:
        safe_dir = shlex.quote(output_dir)
        for cmd in self._commands:
            # Intrinsic shell pipeline (mktemp/curl/tar joined with && and $()); the command
            # strings are static literals defined in _LocalBundling([...]) and the only
            # interpolated value, output_dir, is shlex.quoted above (ARCC BSC1). No external
            # input reaches the shell, so shell=True is safe here.
            result = subprocess.run(  # nosec B602  # static bundling pipeline; only output_dir is interpolated and it is shlex.quoted  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
                cmd.replace("/asset-output", safe_dir),
                shell=True, capture_output=True, text=True,  # nosemgrep: python.lang.security.audit.subprocess-shell-true
            )
            if result.returncode != 0:
                _log.warning("Local bundling failed: %s\nstderr: %s", cmd, result.stderr)
                return False  # fall back to Docker
        return True


class AnnotationStack(cdk.Stack):

    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        Tags.apply(self, module="fiftyone", stage="annotation", environment="dev")

        # Cross-stack ref: output bucket published by WorkstationStack
        annotation_bucket_name = SSMRegistry.get(self, "/idp/fiftyone/output-bucket")

        # ── Lambda Layers (§15.1 R7 — build-time, no vendored blobs) ─
        # Runtime + architecture pinned via CDK enums so CDK validates
        # compatibility between layers and the Lambda function.
        _runtime = lambda_.Runtime.PYTHON_3_12
        _arch = lambda_.Architecture.ARM_64

        # ffmpeg layer — uses BundlingOptions to download a static ARM64 ffmpeg
        # binary at deploy time.  BundlingOptions (not PythonLayerVersion) is
        # used because ffmpeg is a native binary, not a pip package.
        # The Dockerfile in ffmpeg_layer/ documents the canonical build; the
        # bundling command below mirrors it using a registry image so CDK
        # doesn't need `docker build` (avoids eager image build at synth).
        ffmpeg_layer_path = os.path.join(
            os.path.dirname(__file__), "..", "lambdas", "render_video", "ffmpeg_layer",
        )
        ffmpeg_layer = lambda_.LayerVersion(
            self, "FfmpegLayer",
            code=lambda_.Code.from_asset(
                ffmpeg_layer_path,
                bundling=cdk.BundlingOptions(
                    image=cdk.DockerImage.from_registry(
                        "public.ecr.aws/amazonlinux/amazonlinux:2023",
                    ),
                    command=[
                        "bash", "-c",
                        "dnf install -y tar xz && "
                        "curl -L https://johnvansickle.com/ffmpeg/releases/"
                        "ffmpeg-release-arm64-static.tar.xz -o /tmp/ffmpeg.tar.xz && "
                        "mkdir -p /asset-output/bin && "
                        "tar -xf /tmp/ffmpeg.tar.xz -C /tmp --strip-components=1 && "
                        "cp /tmp/ffmpeg /asset-output/bin/ffmpeg",
                    ],
                    local=_LocalBundling([
                        "TMPDIR=$(mktemp -d) && "
                        "curl -fSL https://johnvansickle.com/ffmpeg/releases/"
                        "ffmpeg-release-arm64-static.tar.xz -o $TMPDIR/ffmpeg.tar.xz && "
                        "mkdir -p /asset-output/bin && "
                        "tar -xf $TMPDIR/ffmpeg.tar.xz -C $TMPDIR --strip-components=1 && "
                        "cp $TMPDIR/ffmpeg /asset-output/bin/ffmpeg && "
                        "rm -rf $TMPDIR",
                    ]),
                    output_type=cdk.BundlingOutput.NOT_ARCHIVED,
                ),
            ),
            compatible_runtimes=[_runtime],
            compatible_architectures=[_arch],
            description="Static ffmpeg binary for Lambda (ARM64)",
        )

        # Pillow layer — uses PythonLayerVersion which auto-runs
        # `pip install -r requirements.txt` inside a Docker container,
        # producing the correct linux/ARM64 wheel.  This is the idiomatic
        # CDK pattern for pure-Python + C-extension pip packages.
        pillow_layer_path = os.path.join(
            os.path.dirname(__file__), "..", "lambdas", "render_video", "pillow_layer",
        )
        pillow_layer = lambda_.LayerVersion(
            self, "PillowLayer",
            code=lambda_.Code.from_asset(
                pillow_layer_path,
                bundling=cdk.BundlingOptions(
                    image=cdk.DockerImage.from_registry(
                        "public.ecr.aws/sam/build-python3.12:latest",
                    ),
                    command=[
                        "bash", "-c",
                        "pip install Pillow -t /asset-output/python/ "
                        "--platform manylinux2014_aarch64 --only-binary=:all: "
                        "--python-version 3.12 --implementation cp",
                    ],
                    local=_LocalBundling([
                        "pip install Pillow -t /asset-output/python/ "
                        "--platform manylinux2014_aarch64 --only-binary=:all: "
                        "--python-version 3.12 --implementation cp",
                    ]),
                    output_type=cdk.BundlingOutput.NOT_ARCHIVED,
                ),
            ),
            compatible_runtimes=[_runtime],
            compatible_architectures=[_arch],
            description="Pillow (PIL) for image annotation drawing",
        )

        # ── Lambda Role ───────────────────────────────────────────────
        render_role = iam.Role(
            self, "RenderVideoLambdaRole",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
        )
        render_role.add_to_policy(iam.PolicyStatement(
            actions=["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
            resources=["*"],
        ))
        # Read frames + annotations, write videos — all in annotation bucket
        # Uses deploy-time token from SSMRegistry; Stack.of(self).account avoids hardcoding
        render_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:PutObject"],
            resources=[f"arn:aws:s3:::{annotation_bucket_name}/*"],
        ))

        # ── Lambda Function ───────────────────────────────────────────
        lambdas_root = os.path.join(os.path.dirname(__file__), "..", "lambdas")
        render_fn = lambda_.Function(
            self, "RenderVideoFn",
            function_name="annotation-render-video",
            runtime=_runtime,
            architecture=_arch,
            handler="handler.handler",
            code=lambda_.Code.from_asset(os.path.join(lambdas_root, "render_video")),
            layers=[ffmpeg_layer, pillow_layer],
            role=render_role,
            timeout=cdk.Duration.seconds(300),
            memory_size=1024,
            ephemeral_storage_size=cdk.Size.mebibytes(2048),
        )

        # ── Step Functions ────────────────────────────────────────────
        sfn_role = iam.Role(
            self, "AnnotationVideoSfnRole",
            role_name="idp-fiftyone-annotation-sfn-role",
            assumed_by=iam.ServicePrincipal("states.amazonaws.com"),
        )
        sfn_role.add_to_policy(iam.PolicyStatement(
            actions=["lambda:InvokeFunction"],
            resources=[render_fn.function_arn, f"{render_fn.function_arn}:*"],
        ))

        # SFN definition: Map over input array of 7 camera tasks
        definition = {
            "StartAt": "RenderCameras",
            "States": {
                "RenderCameras": {
                    "Type": "Map",
                    "MaxConcurrency": 7,
                    "ItemsPath": "$.cameras",
                    "Parameters": {
                        "clip_id.$": "$.clip_id",
                        "camera.$": "$$.Map.Item.Value.camera",
                        "source_bucket.$": "$.source_bucket",
                        "source_prefix.$": "$.source_prefix",
                        "annotations_key.$": "$.annotations_key",
                        "output_bucket.$": "$.output_bucket",
                        "output_key.$": "$$.Map.Item.Value.output_key",
                        "n_frames.$": "$.n_frames",
                        "resolution.$": "$.resolution",
                    },
                    "Iterator": {
                        "StartAt": "RenderVideo",
                        "States": {
                            "RenderVideo": {
                                "Type": "Task",
                                "Resource": "arn:aws:states:::lambda:invoke",
                                "Parameters": {
                                    "FunctionName": render_fn.function_arn,
                                    "Payload.$": "$",
                                },
                                "ResultSelector": {"result.$": "$.Payload"},
                                "Retry": [{
                                    "ErrorEquals": ["Lambda.TooManyRequestsException"],
                                    "IntervalSeconds": 5,
                                    "MaxAttempts": 2,
                                    "BackoffRate": 2,
                                }],
                                "End": True,
                            },
                        },
                    },
                    "End": True,
                },
            },
        }

        state_machine = sfn.CfnStateMachine(
            self, "AnnotationVideoStateMachine",
            state_machine_name="idp-fiftyone-annotation-render-videos",
            role_arn=sfn_role.role_arn,
            definition_string=json.dumps(definition),
        )
        state_machine.node.add_dependency(sfn_role)

        # ── SSM Publish + Outputs ─────────────────────────────────────
        SSMRegistry.publish(
            self, "/idp/fiftyone/annotation-sfn-arn", state_machine.ref,
            description="Annotation video rendering state machine ARN",
        )
        cdk.CfnOutput(self, "StateMachineArn", value=state_machine.ref)
        cdk.CfnOutput(self, "RenderFunctionArn", value=render_fn.function_arn)
