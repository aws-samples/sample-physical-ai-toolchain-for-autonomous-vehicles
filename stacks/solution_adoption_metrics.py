"""The Solution Adoption ID and tags in each stack's description (README.md)."""

from __future__ import annotations

SOLUTION_ADOPTION_ID = "uksb-cm92h6r80i"
NAME = "Physical AI Toolchain for Autonomous Vehicles on AWS"
_ATTR = "_solution_adoption_tags"


def tag(scope, name: str) -> None:
    """Adds the tag of an optional construct to its stack's description."""
    import aws_cdk as cdk

    stack = cdk.Stack.of(scope)
    if not hasattr(stack, _ATTR):
        setattr(stack, _ATTR, set())
    getattr(stack, _ATTR).add(name)


def description(component: str, constructs=()) -> str:
    return f"{NAME} ({SOLUTION_ADOPTION_ID}) (tag: {', '.join([component, *sorted(constructs)])})"


def apply(app, on: bool) -> None:
    if not on:
        return
    import aws_cdk as cdk

    from stacks.cost_tags import COMPONENTS

    for s in app.node.children:
        if isinstance(s, cdk.Stack):
            s.template_options.description = description(COMPONENTS[s.stack_name], getattr(s, _ATTR, ()))
