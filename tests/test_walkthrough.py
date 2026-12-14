"""The local walkthrough runs all eleven steps with the real code and leaves the files each step promises."""

from __future__ import annotations

import json
import os

import pytest

from scripts import walkthrough as W

ARGS = ["--rows", "20000", "--fraud-rate", "0.005"]


@pytest.fixture()
def workdir(tmp_path, monkeypatch):
    """Run in an empty folder (no data/creditcard.csv, so synthetic data) and undo the AWS stand-ins after."""
    import drift_monitor
    import inference_api

    monkeypatch.chdir(tmp_path)
    saved_env = dict(os.environ)
    yield tmp_path
    os.environ.clear()
    os.environ.update(saved_env)
    inference_api._runtime = inference_api._s3 = None
    inference_api._record_cache.update(loaded_at=0.0, record=None)
    drift_monitor._s3 = drift_monitor._cw = None
    W._BOOSTERS.clear()


def test_all_steps_run_and_close_the_loop(workdir, capsys):
    assert W.main(["all", *ARGS, "--yes"]) == 0
    out = capsys.readouterr().out
    for number in range(1, 12):
        assert f"STEP {number} of 11" in out
    work = workdir / "build" / "walkthrough"
    assert (workdir / "reports" / "eda" / "summary.md").exists()
    assert (work / "pipeline-v1" / "baseline" / "baseline_profile.json").exists()
    assert (work / "s3" / W.BUCKET / "data" / "raw" / "versions" / "v1" / "_manifest.json").exists()
    assert json.loads((work / "registry" / "model-v1.json").read_text())["status"] == "Approved"
    record = json.loads((work / "s3" / W.BUCKET / "deployments" / "prod" / "current.json").read_text())
    assert record["model_package_version"] == 1
    assert "gets status 400" in out  # the API rejects a bad transaction
    assert "Drift alarm: OK" in out  # normal traffic (step 10)
    assert "Drift alarm: ALARM" in out  # the market change (step 11)
    assert (work / "registry" / "model-v2.json").exists()  # retrained model waiting for approval


def test_a_step_explains_what_to_run_first(workdir):
    with pytest.raises(SystemExit, match="run step 3 first"):
        W.main(["5", *ARGS])


def test_nothing_is_deployed_without_approval(workdir, monkeypatch, capsys):
    for step in ("3", "5", "6"):
        W.main([step, *ARGS])
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    W.main(["7", *ARGS])
    assert "Not approved" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="not approved"):
        W.main(["8", *ARGS])


def test_list_names_every_step(capsys):
    assert W.main(["list"]) == 0
    out = capsys.readouterr().out
    assert out.count("python -m scripts.walkthrough") == 11


def test_local_s3_round_trip(tmp_path):
    s3 = W.LocalS3(str(tmp_path))
    s3.put_object(Bucket="b", Key="a/b/c.json", Body="{}")
    assert s3.get_object(Bucket="b", Key="a/b/c.json")["Body"].read() == b"{}"
    assert [o["Key"] for o in s3.list_objects_v2(Bucket="b", Prefix="a/")["Contents"]] == ["a/b/c.json"]
    with pytest.raises(s3.exceptions.NoSuchKey):
        s3.get_object(Bucket="b", Key="missing")
