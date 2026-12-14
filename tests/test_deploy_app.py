"""Tests for hosting the demo app on AWS: the image's file set, the deploy steps, and the template."""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import zipfile

import pytest

from scripts import deploy_app as D

REPO = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture()
def app_root(tmp_path):
    """A copy of the files the image needs, with a small stand-in model."""
    for name in D.SOURCE_FILES:
        dest = tmp_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(os.path.join(REPO, name), dest)
    model = tmp_path / D.MODEL_DIR
    model.mkdir(parents=True, exist_ok=True)
    for name in D.MODEL_FILES:
        (model / name).write_text("{}" if name.endswith(".json") else "y,p\n0,0.1\n")
    (model / "metadata.json").write_text(json.dumps({"data_source": {"type": "file"}}))
    return str(tmp_path)


def dockerfile_copy_sources() -> list:
    sources = []
    with open(os.path.join(REPO, "Dockerfile")) as fh:
        for line in fh:
            if line.startswith("COPY "):
                parts = line.split()[1:]
                sources.extend(parts[:-1])
    return sources


def test_zip_contains_everything_the_dockerfile_copies(app_root):
    names = {name for _, name in D.source_files(app_root)}
    for src in dockerfile_copy_sources():
        assert src in names or any(n.startswith(src.rstrip("/") + "/") for n in names), src
    assert "Dockerfile" in names


def test_zip_holds_no_data_secrets_or_tests(app_root):
    names = [name for _, name in D.source_files(app_root)]
    assert not [n for n in names if n.startswith(("data/", "tests/", ".github/", "infra/")) or n.endswith(".env")]


def test_same_files_give_the_same_image_tag(app_root):
    files = D.source_files(app_root)
    first, second = D.build_zip(files), D.build_zip(files)
    assert first == second and D.image_tag(first) == D.image_tag(second)
    with open(os.path.join(app_root, "app", "streamlit_app.py"), "a") as fh:
        fh.write("\n# changed\n")
    assert D.image_tag(D.build_zip(D.source_files(app_root))) != D.image_tag(first)
    with zipfile.ZipFile(io.BytesIO(first)) as zf:
        assert "app/model/model.json" in zf.namelist()


def test_missing_model_explains_what_to_run(app_root):
    os.remove(os.path.join(app_root, D.MODEL_DIR, "model.json"))
    with pytest.raises(SystemExit, match="make demo-model"):
        D.source_files(app_root)


def test_app_url_always_has_a_scheme():
    assert (
        D.app_url({"AppUrl": "fraud-mlops-app.ecs.us-east-1.on.aws"}) == "https://fraud-mlops-app.ecs.us-east-1.on.aws"
    )
    assert D.app_url({"AppUrl": "https://x.on.aws/"}) == "https://x.on.aws/"
    assert D.app_url({}) == ""


class _FakeSession:
    def __init__(self, *args, **kwargs):
        pass

    def client(self, name, **kwargs):
        return object()


def _wire(monkeypatch, app_root, existing_images):
    calls = []
    state = {"outputs": {}}

    def fake_deploy_stack(tag, live_mode):
        calls.append(("deploy", tag, live_mode))
        state["outputs"] = {
            "RepositoryUri": "123456789012.dkr.ecr.us-east-1.amazonaws.com/fraud-mlops-app",
            "BuildProjectName": "fraud-mlops-app-image",
            "SourceBucketName": "bucket",
            **({"AppUrl": "fraud-mlops-app.ecs.us-east-1.on.aws"} if tag else {}),
        }

    monkeypatch.setattr(D.boto3.session, "Session", _FakeSession)
    monkeypatch.setattr(D, "ROOT", app_root)
    monkeypatch.setattr(D, "source_files", lambda root=None: D.__dict__["_orig_source_files"](app_root))
    monkeypatch.setattr(D, "is_synthetic", lambda root=None: False)
    monkeypatch.setattr(D, "stack_status", lambda cfn: "CREATE_COMPLETE" if state["outputs"] else "NONE")
    monkeypatch.setattr(D, "stack_outputs", lambda cfn: dict(state["outputs"]))
    monkeypatch.setattr(D, "deploy_stack", fake_deploy_stack)
    monkeypatch.setattr(D, "image_exists", lambda ecr, uri, tag: tag in existing_images)
    monkeypatch.setattr(D, "build_image", lambda session, outputs, zip_bytes, tag: calls.append(("build", tag)))
    return calls


D._orig_source_files = D.source_files


def test_first_deploy_creates_the_stack_then_builds_then_runs_the_image(monkeypatch, app_root):
    calls = _wire(monkeypatch, app_root, existing_images=set())
    url = D.deploy("off")
    tag = calls[1][1]
    assert calls == [("deploy", "", "off"), ("build", tag), ("deploy", tag, "off")]
    assert re.fullmatch(r"[0-9a-f]{12}", tag)
    assert url == "https://fraud-mlops-app.ecs.us-east-1.on.aws"


def test_unchanged_code_is_not_rebuilt(monkeypatch, app_root):
    tag = D.image_tag(D.build_zip(D.source_files(app_root)))
    calls = _wire(monkeypatch, app_root, existing_images={tag})
    D.deploy("on")
    assert ("build", tag) not in calls
    assert calls[-1] == ("deploy", tag, "on")


def test_template_matches_the_container():
    with open(os.path.join(REPO, "infra", "app.yaml")) as fh:
        template = fh.read()
    with open(os.path.join(REPO, "Dockerfile")) as fh:
        dockerfile = fh.read()
    assert "ContainerPort: 8501" in template and "EXPOSE 8501" in dockerfile and "--server.port=8501" in dockerfile
    assert "HealthCheckPath: /_stcore/health" in template  # Streamlit's health endpoint
    assert "Name: DEMO_LIVE_MODE" in template
