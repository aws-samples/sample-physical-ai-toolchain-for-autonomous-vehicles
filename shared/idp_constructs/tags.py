"""IDP cost allocation tagging utility."""

import aws_cdk as cdk
import constructs


class Tags:
    """Consistent cost allocation tagging across all IDP resources.

    Applies ``idp:``-prefixed tags to a CDK scope and all its children.
    Callers are responsible for invoking ``Tags.apply`` on each scope
    that requires tagging — constructs do NOT auto-tag internally.
    """

    @staticmethod
    def apply(
        scope: constructs.Construct,
        *,
        module: str,
        stage: str,
        environment: str,
    ) -> None:
        """Apply IDP cost allocation tags to *scope* and its descendants.

        Args:
            scope: CDK construct (typically a Stack) to tag.
            module: IDP module name, e.g. ``"nurec"``.
            stage: Pipeline / model stage, e.g. ``"6b"``.
            environment: Deployment environment, e.g. ``"production"``.
        """
        tags = cdk.Tags.of(scope)
        tags.add("idp:module", module)
        tags.add("idp:stage", stage)
        tags.add("idp:environment", environment)
