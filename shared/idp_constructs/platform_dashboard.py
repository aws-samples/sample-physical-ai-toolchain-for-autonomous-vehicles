"""Cross-module platform overview dashboard.

Assembles a single CloudWatch dashboard rendering one high-signal row per
module. Every resource reference is resolved via :class:`SSMRegistry.get`
so this construct has ZERO CDK-time dependencies on module stacks — it
simply reads the ``/idp/*`` SSM contract.

Rows produced (one per module, each followed by a primary bucket row):

  * ncore     — SFN, output bucket
  * nurec     — SFN, output bucket
  * curate    — tag-extraction SFN, output bucket
  * fiftyone  — annotation SFN, output bucket
  * alpasim   — ASG, output bucket
  * transfer  — SFN, output bucket

NO alarms, NO custom metrics.
"""

from typing import Optional

import aws_cdk as cdk
import constructs

from .dashboard import IdpDashboard
from .ssm_registry import SSMRegistry


class IdpPlatformDashboard(constructs.Construct):
    """Top-level IDP platform overview dashboard.

    Attrs:
        dashboard: The underlying :class:`IdpDashboard`.
    """

    # Ordered list of (section_heading, sfn_ssm_path, bucket_ssm_path).
    # ``sfn_ssm_path`` may be ``None`` for modules whose primary workload
    # is an ASG (e.g. alpasim) — in that case a synthetic ASG row is
    # emitted via ``asg_ssm_path`` instead.
    _MODULES: list[tuple[str, Optional[str], str]] = [
        ("# ncore",     "/idp/ncore/state-machine-arn",        "/idp/ncore/output-bucket"),
        ("# nurec",     "/idp/nurec/state-machine-arn",        "/idp/nurec/output-bucket"),
        ("# curate",    "/idp/curate/tag-extraction-sfn-arn",  "/idp/curate/output-bucket"),
        ("# fiftyone",  "/idp/fiftyone/annotation-sfn-arn",    "/idp/fiftyone/output-bucket"),
        ("# alpasim",   None,                                  "/idp/alpasim/output-bucket"),
        ("# transfer",  "/idp/transfer/state-machine-arn",     "/idp/transfer/output-bucket"),
    ]

    def __init__(
        self,
        scope: constructs.Construct,
        construct_id: str,
        *,
        dashboard_name: str = "idp-overview",
        period: Optional[cdk.Duration] = None,
    ) -> None:
        """Create the platform overview dashboard.

        Args:
            scope: CDK construct scope.
            construct_id: Construct ID.
            dashboard_name: Physical dashboard name. Defaults to ``idp-overview``.
            period: Default metric period (defaults to 5 minutes).
        """
        super().__init__(scope, construct_id)

        self.dashboard: IdpDashboard = IdpDashboard(
            self,
            "OverviewDashboard",
            dashboard_name=dashboard_name,
            period=period,
        )

        for heading, sfn_path, bucket_path in self._MODULES:
            self.dashboard.add_text_widget(heading)

            if sfn_path is not None:
                self.dashboard.add_step_function_widget(
                    SSMRegistry.get(self, sfn_path),
                )
            else:
                # alpasim has no SFN; surface its ASG instead so every
                # module row carries at least one compute-signal widget.
                self.dashboard.add_asg_widget(
                    SSMRegistry.get(self, "/idp/alpasim/asg-name"),
                )

            self.dashboard.add_s3_bucket_widget(
                SSMRegistry.get(self, bucket_path),
            )
