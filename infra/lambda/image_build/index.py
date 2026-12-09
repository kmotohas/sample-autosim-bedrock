"""Custom resource: build the container images in CodeBuild during `cdk deploy`.

on_event starts one CodeBuild build per Create/Update. is_complete polls it, so
the stack finishes only after both images are in ECR with the asset-hash tag.
"""
import os

import boto3

codebuild = boto3.client("codebuild")


def on_event(event, _context):
    request = event["RequestType"]
    if request == "Delete":
        return {"PhysicalResourceId": event.get("PhysicalResourceId", "image-build")}
    props = event["ResourceProperties"]
    build = codebuild.start_build(
        projectName=props.get("ProjectName", os.environ["PROJECT_NAME"]),
        idempotencyToken=event["RequestId"][:64],
        environmentVariablesOverride=[
            {"name": "IMAGE_TAG", "value": props["ImageTag"], "type": "PLAINTEXT"},
        ],
    )["build"]
    project = props.get("ProjectName", "main")
    return {"PhysicalResourceId": f"image-build-{project}-{props['ImageTag']}", "Data": {"BuildId": build["id"]}}


def is_complete(event, _context):
    if event["RequestType"] == "Delete":
        return {"IsComplete": True}
    build_id = event["Data"]["BuildId"]
    build = codebuild.batch_get_builds(ids=[build_id])["builds"][0]
    status = build["buildStatus"]
    if status == "IN_PROGRESS":
        return {"IsComplete": False}
    if status != "SUCCEEDED":
        raise RuntimeError(f"CodeBuild {build_id} ended with {status}; see the build log in CloudWatch")
    return {"IsComplete": True, "Data": {"BuildId": build_id}}
