"""Tests for the AWS Deadline Cloud backend of GR00T N1.7 fine-tuning.

Run with `python -m pytest isaac-gr00t-on-aws/tests` from the repository root. No AWS API is called.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
pytest.importorskip("boto3")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training" / "gr00t"))

import submit_batch_training_n17 as batch  # noqa: E402
import submit_deadline_training_n17 as deadline  # noqa: E402

BUNDLE = REPO / "isaac-gr00t-on-aws" / "deadline" / "gr00t_finetune_n17"
TEMPLATE = yaml.safe_load((BUNDLE / "template.yaml").read_text())
PARAMS = {p["name"]: p for p in TEMPLATE["parameterDefinitions"]}
JOB_ENV = {e["name"]: e for e in TEMPLATE["jobEnvironments"]}["TrainingSettings"]["variables"]


OUTPUTS = {
    "deadline_farm_id": "farm-1",
    "deadline_queue_id": "queue-1",
    "deadline_datasets_bucket": "datasets",
    "deadline_checkpoints_bucket": "checkpoints",
    "deadline_hf_token_secret": "arn:aws:secretsmanager:us-east-2:123456789012:secret:x/hf-token-AbCdEf",
}


def submit(monkeypatch, *argv, outputs=OUTPUTS):
    """Run a submission with fake Terraform outputs. Returns the deadline argv and its job parameters."""
    captured = []

    class Done:
        returncode = 0

    def run(cmd, check=False):
        captured.extend(cmd)
        return Done()

    monkeypatch.setattr(deadline, "terraform_outputs", lambda: outputs)
    monkeypatch.setattr(deadline.subprocess, "run", run)
    assert deadline.main(["--accept-nvidia-gr00t-license", *argv]) == 0
    return captured, dict(v.split("=", 1) for f, v in zip(captured, captured[1:]) if f == "-p")


def test_job_environment_uses_only_declared_parameters():
    used = {name for value in JOB_ENV.values() for name in re.findall(r"{{Param\.(\w+)}}", value)}
    assert used <= set(PARAMS)


def test_template_defaults_match_the_batch_submitter():
    assert PARAMS["MaxSteps"]["default"] == batch.DEFAULT_MAX_STEPS
    assert PARAMS["BatchSize"]["default"] == batch.DEFAULT_BATCH_SIZE
    assert PARAMS["GradAccumSteps"]["default"] == batch.DEFAULT_GRAD_ACCUM_STEPS
    assert PARAMS["TuneVisual"]["default"] == ("1" if batch.DEFAULT_TUNE_VISUAL else "0")
    assert PARAMS["EmbodimentConfig"]["default"] == "g1_dex3"


def test_license_is_not_accepted_by_default():
    assert PARAMS["AcceptNvidiaGr00tModelLicense"]["default"] == "false"


def test_groot_commit_matches_the_batch_image():
    dockerfile = (REPO / "containers" / "gr00t-training" / "Dockerfile.n17").read_text()
    commit = re.search(r"^ARG GROOT_COMMIT=([0-9a-f]{40})$", dockerfile, re.M).group(1)
    assert PARAMS["GrootCommit"]["default"] == commit


def test_unset_values_come_from_terraform_and_the_template(monkeypatch):
    cmd, parameters = submit(monkeypatch)
    assert cmd[cmd.index("--farm-id") + 1] == "farm-1"
    assert cmd[cmd.index("--queue-id") + 1] == "queue-1"
    assert "--yes" in cmd
    # The CLI refuses PATH defaults that resolve outside the bundle, so the submit script supplies this path.
    assert "default" not in PARAMS["TrainingCodeDir"]
    code = Path(parameters.pop("TrainingCodeDir"))
    assert (code / "train_entrypoint_n17.py").is_file() and (code / "g1_dex3_modality_config.py").is_file()
    assert parameters == {
        "AcceptNvidiaGr00tModelLicense": "true",
        "AwsRegion": batch.DEFAULT_REGION,
        "CheckpointBucket": "checkpoints",
        "DatasetS3Uri": f"s3://datasets/{batch.DEFAULT_DATASET_PREFIX}",
        "HfTokenSecretId": OUTPUTS["deadline_hf_token_secret"],
    }


def test_flags_override_terraform_and_the_template(monkeypatch):
    values = {
        "--dataset-s3-uri": ("DatasetS3Uri", "s3://mine/d/"),
        "--checkpoint-bucket": ("CheckpointBucket", "mine"),
        "--checkpoint-prefix": ("CheckpointPrefix", "checkpoints/test"),
        "--hf-token-secret-id": ("HfTokenSecretId", "mine"),
        "--max-steps": ("MaxSteps", "20"),
        "--embodiment-config": ("EmbodimentConfig", "ur3"),
        "--batch-size": ("BatchSize", "4"),
        "--grad-accum-steps": ("GradAccumSteps", "4"),
        "--learning-rate": ("LearningRate", "2e-4"),
        "--base-model": ("BaseModel", "org/model"),
        "--region": ("AwsRegion", "us-west-2"),
    }
    argv = [token for flag, (_, value) in values.items() for token in (flag, value)]
    _, parameters = submit(monkeypatch, "--tune-visual", *argv)
    assert parameters["TuneVisual"] == "1"
    assert set(parameters) <= set(PARAMS)
    for name, value in values.values():
        assert parameters[name] == value


def test_a_missing_terraform_output_is_an_error(monkeypatch, capsys):
    outputs = {**OUTPUTS, "deadline_checkpoints_bucket": None}
    with pytest.raises(SystemExit):
        submit(monkeypatch, outputs=outputs)
    assert "--checkpoint-bucket" in capsys.readouterr().err


def test_dry_run_calls_nothing(monkeypatch, capsys):
    def fail(*_args, **_kwargs):
        raise AssertionError("dry run must not call AWS or Terraform")

    monkeypatch.setattr(deadline.subprocess, "run", fail)
    assert deadline.main(["--dry-run", "--max-steps", "15"]) == 0
    out = capsys.readouterr().out
    assert "deadline bundle submit" in out
    assert "MaxSteps=15" in out


def test_submission_requires_the_license_flag():
    with pytest.raises(SystemExit):
        deadline.main(["--farm-id", "farm-1", "--queue-id", "queue-1"])


def test_batch_backend_flag_routes_to_deadline(monkeypatch):
    called = []
    monkeypatch.setattr(deadline, "main", called.append)
    monkeypatch.setattr(sys, "argv", ["submit_batch_training_n17.py", "--backend", "deadline", "--dry-run"])
    batch.main()
    assert called == [["--dry-run"]]


def test_batch_flag_abbreviations_still_work(monkeypatch, capsys):
    argv = ["submit_batch_training_n17.py", "--dry-run", "--ba", "4", "--dataset-s3-uri", "s3://b/d/"]
    monkeypatch.setattr(sys, "argv", argv)
    batch.main()
    assert '"BATCH_SIZE"' in capsys.readouterr().out
