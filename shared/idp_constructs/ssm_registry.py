"""Centralized SSM parameter read/write with consistent naming."""

import aws_cdk.aws_ssm as ssm
import constructs

IDP_PREFIX = "/idp"


class SSMRegistry:
    """Centralized SSM parameter discovery for IDP modules.

    All paths must start with ``/idp``. SecureString paths must be under
    ``/idp/credentials``.
    """

    @staticmethod
    def publish(
        scope: constructs.Construct,
        path: str,
        value: str,
        description: str = "",
    ) -> ssm.StringParameter:
        """Publish a parameter for cross-module discovery.

        Args:
            scope: CDK construct scope.
            path: SSM parameter path (must start with ``/idp``).
            value: Parameter value.
            description: Optional description; defaults to ``"IDP: {path}"``.

        Returns:
            The created ``StringParameter``.

        Raises:
            ValueError: If *path* does not start with ``/idp``.
        """
        if not path.startswith(IDP_PREFIX):
            raise ValueError(f"SSM path must start with {IDP_PREFIX}: {path}")
        return ssm.StringParameter(
            scope,
            f"SSM{path.replace('/', '-')}",
            parameter_name=path,
            string_value=value,
            description=description or f"IDP: {path}",
        )

    @staticmethod
    def get(scope: constructs.Construct, path: str) -> str:
        """Read a parameter value via deploy-time resolution (``{{resolve:ssm:...}}``).

        This is the correct default for reading SSM parameters created by
        sibling stacks in the same CDK app.  The returned string is a CDK
        token that CloudFormation resolves at deploy time — no AWS credentials
        are needed during ``cdk synth``.

        Args:
            scope: CDK construct scope.
            path: SSM parameter path (must start with ``/idp``).

        Returns:
            A string token resolved during deployment.

        Note:
            The returned ``str`` is a CDK token unresolved until deploy-time;
            callers must not treat it as a literal Python string.

        Raises:
            ValueError: If *path* does not start with ``/idp``.
        """
        if not path.startswith(IDP_PREFIX):
            raise ValueError(f"SSM path must start with {IDP_PREFIX}: {path}")
        # TODO: §5.3 shows an optional region kwarg for cross-region lookup.
        # value_for_string_parameter does not natively support cross-region.
        # Defer to future work per §5.3.
        return ssm.StringParameter.value_for_string_parameter(scope, path)

    @staticmethod
    def lookup(scope: constructs.Construct, path: str) -> str:
        """Read a parameter value via synth-time context lookup.

        Unlike :meth:`get`, this resolves the value during ``cdk synth`` and
        caches it in ``cdk.context.json``.  Use only when the concrete value
        is required at synthesis (e.g. VPC ID lookups).  Requires valid AWS
        credentials at synth time.

        Args:
            scope: CDK construct scope.
            path: SSM parameter path (must start with ``/idp``).

        Returns:
            A string resolved at synthesis time.

        Raises:
            ValueError: If *path* does not start with ``/idp``.
        """
        if not path.startswith(IDP_PREFIX):
            raise ValueError(f"SSM path must start with {IDP_PREFIX}: {path}")
        return ssm.StringParameter.value_from_lookup(scope, path)

    @staticmethod
    def secure_path(path: str) -> str:
        """Return the SSM path for a SecureString (runtime resolution only).

        Args:
            path: SSM path (must be under ``/idp/credentials``).

        Returns:
            The path unchanged.

        Raises:
            ValueError: If *path* is not under ``/idp/credentials``.
        """
        if not path.startswith(f"{IDP_PREFIX}/credentials"):
            raise ValueError(
                f"SecureString path must be under {IDP_PREFIX}/credentials: {path}"
            )
        return path
