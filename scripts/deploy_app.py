"""Host the demo app on AWS: build its container image in CodeBuild and run it on ECS Express Mode.

    make app-deploy                 # build (if the code changed) and deploy; prints the https address
    make app-deploy LIVE_MODE=on    # also let the hosted app call your live scoring API
    make app-url                    # print the address again
    make app-delete                 # delete the app and everything it created

Steps: (1) create the app stack without a service (ECR repository, build project, roles);
(2) zip only the files the Dockerfile needs, upload them, and let CodeBuild build and push the
image, tagged with a hash of those files, so an unchanged app is never rebuilt; (3) deploy the
stack again with that tag, which creates or updates the Express Mode service. No Docker needed.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import subprocess
import sys
import time
import zipfile
from typing import Dict, List, Tuple

import boto3

from src import config

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
TEMPLATE = os.path.join(ROOT, "infra", "app.yaml")
STACK = os.environ.get("APP_STACK_NAME", f"{config.PROJECT}-app")
SOURCE_KEY = "app-source.zip"
FIXED_TIME = (2020, 1, 1, 0, 0, 0)  # same zip bytes for the same files, so the hash is stable

# Everything the Dockerfile copies, and nothing else (no data, no credentials, no tests).
SOURCE_FILES = [
    "Dockerfile",
    ".dockerignore",
    ".streamlit/config.toml",
    "app/__init__.py",
    "app/requirements.txt",
    "app/build_model.py",
    "app/demo_core.py",
    "app/streamlit_app.py",
    "src/__init__.py",
    "src/config.py",
    "src/ml/features.py",
    "scripts/__init__.py",
    "scripts/generate_data.py",
    "scripts/api_client.py",
    "docs/architecture.png",
]
MODEL_DIR = "app/model"
MODEL_FILES = [
    "model.json",
    "metadata.json",
    "baseline_profile.json",
    "samples.csv",
    "traffic.csv",
    "test_predictions.csv",
]


def source_files(root: str = ROOT) -> List[Tuple[str, str]]:
    """(path on disk, path in the zip) for every file the image needs."""
    missing_model = [f for f in MODEL_FILES if not os.path.exists(os.path.join(root, MODEL_DIR, f))]
    if missing_model:
        raise SystemExit("The demo model is missing: run `make demo-model` first (it uses data/creditcard.csv).")
    names = SOURCE_FILES + [f"{MODEL_DIR}/{f}" for f in MODEL_FILES]
    missing = [n for n in names if not os.path.exists(os.path.join(root, n))]
    if missing:
        raise SystemExit(f"Missing files: {', '.join(missing)}")
    return [(os.path.join(root, n), n) for n in sorted(names)]


def build_zip(files: List[Tuple[str, str]]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for path, name in files:
            info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            with open(path, "rb") as fh:
                zf.writestr(info, fh.read())
    return buffer.getvalue()


def image_tag(zip_bytes: bytes) -> str:
    return hashlib.sha256(zip_bytes).hexdigest()[:12]


def is_synthetic(root: str = ROOT) -> bool:
    import json

    with open(os.path.join(root, MODEL_DIR, "metadata.json")) as fh:
        return json.load(fh).get("data_source", {}).get("type") != "file"


# ---------------------------------------------------------------------------- CloudFormation


def stack_outputs(cfn) -> Dict[str, str]:
    try:
        stack = cfn.describe_stacks(StackName=STACK)["Stacks"][0]
    except cfn.exceptions.ClientError as exc:
        if "does not exist" in str(exc):
            return {}
        raise
    return {o["OutputKey"]: o["OutputValue"] for o in stack.get("Outputs", [])}


def stack_status(cfn) -> str:
    try:
        return cfn.describe_stacks(StackName=STACK)["Stacks"][0]["StackStatus"]
    except cfn.exceptions.ClientError as exc:
        if "does not exist" in str(exc):
            return "NONE"
        raise


def deploy_stack(image_tag_value: str, live_mode: str) -> None:
    """Create or update the app stack with the AWS CLI (it waits and shows a clear error)."""
    cmd = [
        "aws", "cloudformation", "deploy",
        "--stack-name", STACK,
        "--template-file", TEMPLATE,
        "--capabilities", "CAPABILITY_IAM",
        "--no-fail-on-empty-changeset",
        "--region", config.region(),
        "--parameter-overrides",
        f"ProjectName={config.PROJECT}",
        f"ImageTag={image_tag_value}",
        f"LiveMode={live_mode}",
    ]  # fmt: skip
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise SystemExit(
            f"Deploying {STACK} failed. Open CloudFormation > Stacks > {STACK} > Events and read the first "
            "red line (Step 15.4 of the guide lists the usual causes)."
        )


def app_url(outputs: Dict[str, str]) -> str:
    url = outputs.get("AppUrl", "")
    if url and not url.startswith("http"):
        url = f"https://{url}"
    return url


# ---------------------------------------------------------------------------- image build


def image_exists(ecr, repository_uri: str, tag: str) -> bool:
    name = repository_uri.split("/", 1)[1]
    try:
        ecr.describe_images(repositoryName=name, imageIds=[{"imageTag": tag}])
        return True
    except ecr.exceptions.ImageNotFoundException:
        return False


def build_image(session, outputs: Dict[str, str], zip_bytes: bytes, tag: str, poll: float = 15.0) -> None:
    s3 = session.client("s3")
    codebuild = session.client("codebuild")
    s3.put_object(Bucket=outputs["SourceBucketName"], Key=SOURCE_KEY, Body=zip_bytes)
    print(
        f"Uploaded the app's source ({len(zip_bytes) / 1e6:.1f} MB) to s3://{outputs['SourceBucketName']}/{SOURCE_KEY}"
    )
    build = codebuild.start_build(
        projectName=outputs["BuildProjectName"],
        environmentVariablesOverride=[{"name": "IMAGE_TAG", "value": tag, "type": "PLAINTEXT"}],
    )["build"]
    print(f"Building image {outputs['RepositoryUri']}:{tag} in CodeBuild (3-6 min)...")
    last_phase = None
    while True:
        build = codebuild.batch_get_builds(ids=[build["id"]])["builds"][0]
        phase = build.get("currentPhase")
        if phase != last_phase:
            print(f"  ... {phase}")
            last_phase = phase
        if build["buildStatus"] != "IN_PROGRESS":
            break
        time.sleep(poll)
    if build["buildStatus"] != "SUCCEEDED":
        link = build.get("logs", {}).get("deepLink", "CodeBuild > Build history in the console")
        raise SystemExit(f"Image build {build['buildStatus']}. Build log: {link}")
    print(f"  image pushed: {outputs['RepositoryUri']}:{tag}")


# ---------------------------------------------------------------------------- commands


def deploy(live_mode: str) -> str:
    session = boto3.session.Session(region_name=config.region())
    cfn = session.client("cloudformation")
    files = source_files()
    if is_synthetic():
        print(
            "Warning: app/model was built from synthetic data. Run `make demo-model` with data/creditcard.csv "
            "before you share the app."
        )
    zip_bytes = build_zip(files)
    tag = image_tag(zip_bytes)

    status = stack_status(cfn)
    if status in ("ROLLBACK_COMPLETE", "ROLLBACK_FAILED"):
        raise SystemExit(f"{STACK} is in {status} after a failed first attempt: run `make app-delete`, then try again.")
    outputs = stack_outputs(cfn)
    if not outputs:
        print(f"Creating {STACK} (repository, build project, roles)...")
        deploy_stack("", live_mode)
        outputs = stack_outputs(cfn)

    if image_exists(session.client("ecr"), outputs["RepositoryUri"], tag):
        print(f"Image {tag} already built for this exact code: skipping the build.")
    else:
        build_image(session, outputs, zip_bytes, tag)

    print(f"Deploying the app ({STACK}, image {tag}, live mode {live_mode}); the first time takes 5-10 min...")
    deploy_stack(tag, live_mode)
    url = app_url(stack_outputs(cfn))
    print(f"\nThe app is live at: {url}")
    print("It can take a minute or two after this for the load balancer to pass its first health checks.")
    return url


def delete() -> None:
    session = boto3.session.Session(region_name=config.region())
    cfn = session.client("cloudformation")
    outputs = stack_outputs(cfn)
    if not outputs and stack_status(cfn) == "NONE":
        print(f"{STACK} does not exist: nothing to delete.")
        return
    bucket = outputs.get("SourceBucketName")
    if bucket:
        s3 = session.resource("s3")
        s3.Bucket(bucket).objects.all().delete()
        print(f"  emptied s3://{bucket}")
    print(f"Deleting {STACK} (service, load balancer, repository and images, roles); takes 5-10 min...")
    cfn.delete_stack(StackName=STACK)
    cfn.get_waiter("stack_delete_complete").wait(StackName=STACK, WaiterConfig={"Delay": 15, "MaxAttempts": 80})
    print(f"  deleted {STACK}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Host the demo app on AWS (ECS Express Mode)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--url", action="store_true", help="print the app's address")
    group.add_argument("--delete", action="store_true", help="delete the hosted app")
    parser.add_argument("--live-mode", choices=["off", "on"], default="off")
    args = parser.parse_args(argv)

    if args.url:
        url = app_url(stack_outputs(boto3.client("cloudformation", region_name=config.region())))
        print(url or f"{STACK} has no running app yet: run `make app-deploy`.")
        return 0
    if args.delete:
        delete()
        return 0
    deploy(args.live_mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
