"""Synth smoke tests for FiftyOne CDK stacks."""
from aws_cdk.assertions import Template


def test_workstation_stack_synthesizes(workstation_template: Template):
    """WorkstationStack synthesizes without error and creates an ASG."""
    workstation_template.has_resource("AWS::AutoScaling::AutoScalingGroup", {})


def test_annotation_stack_synthesizes(annotation_template: Template):
    """AnnotationStack synthesizes without error and creates a state machine."""
    annotation_template.has_resource("AWS::StepFunctions::StateMachine", {
        "Properties": {
            "StateMachineName": "idp-fiftyone-annotation-render-videos",
        },
    })
