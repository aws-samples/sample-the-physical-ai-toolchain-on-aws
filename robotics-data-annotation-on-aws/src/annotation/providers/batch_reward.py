"""Reward providers that run as AWS Batch jobs — Robometer (outcome) and Robo-Dopamine (process).

Reward models are heavy and batchable, so they run as Batch jobs rather than always-on endpoints:
the provider submits a job, waits for it, and reads the job's JSON result from S3. All of that is
behind an injectable `runner`, so the providers are unit-tested offline with a fake runner.

Runner contract: `runner(payload: dict) -> dict`, where the returned dict carries
`{"outcome": float}` and/or `{"process": [float, ...]}`.

The default runner (AWS Batch) is a fail-closed stub until a job queue + definition are configured,
so nothing silently no-ops. Wire it by passing `job_queue`, `job_definition`, and `s3_output`, or
inject your own runner.
"""
from __future__ import annotations

from typing import Any, Callable

from annotation.providers.base import Episode, RewardResult, Segment
from annotation.providers.registry import register

Runner = Callable[[dict], dict]


class BatchRewarder:
    def __init__(
        self,
        kind: str,
        name: str,
        job_queue: str | None = None,
        job_definition: str | None = None,
        s3_output: str | None = None,
        region: str | None = None,
        client: Any | None = None,
        runner: Runner | None = None,
    ):
        self.kind = kind
        self.name = name
        self.version = job_definition or name
        self.job_queue = job_queue
        self.job_definition = job_definition
        self.s3_output = s3_output
        self._region = region
        self._client = client
        self._runner: Runner = runner or self._default_runner

    def score(self, ep: Episode, segments: list[Segment]) -> RewardResult:
        payload = {
            "episode_id": ep.id,
            "instruction": ep.instruction,
            "views": [v.model_dump() for v in ep.views],
            "segments": [{"start_s": s.start_s, "end_s": s.end_s} for s in segments],
            "kind": self.kind,
        }
        out = self._runner(payload)
        return RewardResult(outcome=out.get("outcome"), process=out.get("process"))

    # --- default AWS Batch runner (fail-closed until configured) --------------------------------
    @property
    def client(self) -> Any:
        if self._client is None:
            import boto3

            self._client = boto3.client("batch", region_name=self._region)
        return self._client

    def _default_runner(self, payload: dict) -> dict:
        if not (self.job_queue and self.job_definition and self.s3_output):
            raise RuntimeError(
                f"{self.name}: AWS Batch runner not configured. Provide job_queue, "
                "job_definition, and s3_output in the run config, or inject a runner."
            )
        # Submit a Batch job that runs the reward model and writes <s3_output>/<id>.json, wait, read.
        import json
        import time
        from urllib.parse import urlparse

        import boto3

        submit = self.client.submit_job(
            jobName=f"reward-{self.kind}-{payload['episode_id']}",
            jobQueue=self.job_queue,
            jobDefinition=self.job_definition,
            parameters={"payload": json.dumps(payload)},
        )
        job_id = submit["jobId"]
        while True:
            desc = self.client.describe_jobs(jobs=[job_id])["jobs"][0]
            status = desc["status"]
            if status == "SUCCEEDED":
                break
            if status == "FAILED":
                raise RuntimeError(f"{self.name}: Batch job {job_id} failed")
            time.sleep(10)
        parsed = urlparse(f"{self.s3_output.rstrip('/')}/{payload['episode_id']}.json")
        s3 = boto3.client("s3", region_name=self._region)
        body = s3.get_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))["Body"].read()
        return json.loads(body)


class RobometerRewarder(BatchRewarder):
    def __init__(self, **opts):
        super().__init__(kind="outcome", name="batch:robometer", **opts)


class RoboDopamineRewarder(BatchRewarder):
    def __init__(self, **opts):
        super().__init__(kind="process", name="batch:robo-dopamine", **opts)


def register_batch_rewards() -> None:
    register("rewarder", "batch:robometer", RobometerRewarder)
    register("rewarder", "batch:robo-dopamine", RoboDopamineRewarder)
