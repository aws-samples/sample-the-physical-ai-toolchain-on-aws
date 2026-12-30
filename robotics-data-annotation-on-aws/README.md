# Robotics Data Annotation Pipeline

Turn raw robot/human manipulation video into labeled **LeRobot v2** datasets — action
**segments**, **captions**, and **reward** scores — that feed the Training and
Synthetic-Data-Generation stages of the
[Physical AI Toolchain on AWS](https://github.com/aws-samples/sample-the-physical-ai-toolchain-on-aws).

It plays the functional role of NVIDIA Flora, but with **pluggable** models you can actually ship —
**Amazon Bedrock GPT‑6 (Astra / Sol)** and **Qwen3‑VL** today, your own **SageMaker**-hosted models
when you want them, and a **mock** provider for offline/CI. Nothing in the pipeline is tied to a
specific model: providers plug in behind protocols + a registry, selected by config.

> Position in the flywheel: Data → **[Annotate ← here]** → Train (GR00T) → Validate → Deploy → Feedback.

---

## Studio (web UI)

A single-user, loopback web app: upload video, run inference, and review the results with the
video + labels side by side. Two tabs — **Single inference** and **Batch inference** — with a
**model picker** per run.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export AWS_PROFILE=<profile> AWS_REGION=us-east-1          # for the Bedrock models
PYTHONPATH=src python -m annotation.cli studio --root studio_data
# opens http://127.0.0.1:<port>/  (loopback only)
```

**Batch inference** — upload many clips, pick a model, run, and browse datasets/episodes with status:

![Batch inference](docs/ui/batch.png)

**Review** — the video with its labels: a labeled segment timeline, roomy editable label cards
(caption / start / end / status / outcome / process), a live caption overlay while playing, and the
raw labelled-data formats (annotation JSON + LeRobot v2):

![Review](docs/ui/review.png)

*(Review shows a real GPT‑6 Astra run on a sample DROID clip — see the provider provenance in the
Raw labels panel. Reward scores are mock in this shot.)*

---

## How it works

Each episode moves through an automated pipeline, then a human reviews before export:

```
upload → segment → caption → reward → review → approved → export (LeRobot v2)
            └──────── model providers ────────┘   └ single reviewer (you) ┘
```

- **segment / caption / reward** are **pluggable providers** (below). Segmenter output is
  normalized (sorted, clamped, non-overlapping) before captioning/reward see it.
- Model output is a **pre-annotation**; nothing exports until the reviewer **approves**.
- Each field records whether its final value came from a **model or a human**
  (`meta/annotation_provenance.json`).

## Models (pluggable)

Pick per run in the Studio dropdown, or by config for the CLI.

| Task | Providers available |
|---|---|
| Segmentation | `bedrock` (GPT‑6 / Qwen3‑VL), `sagemaker:qwen` (self-host), `mock` |
| Captioning | `bedrock` (GPT‑6 / Qwen3‑VL), `sagemaker:qwen`, `mock` |
| Reward (outcome) | `batch:robometer`, `mock-outcome` |
| Reward (process) | `batch:robo-dopamine`, `mock-process` |

**Adding a model** is ~30 lines and touches no pipeline code: implement the protocol
(`Segmenter` / `Captioner` / `Rewarder` in `src/annotation/providers/base.py`),
`register(...)` it, reference it in a config (or add a `MODEL_PROFILES` entry to expose it in the
UI), and make it pass `tests/conformance.py`.

## Human-in-the-loop (single reviewer)

Review is single-user — the person running the pipeline reviews, corrects, and approves. The
Studio **Review** screen (or `pai annotate review` for a standalone loopback window) is the UI;
reach it over an **SSH tunnel** when the pipeline runs on a remote box. No multi-reviewer
workforce or consolidation.

## CLI

```bash
PYTHONPATH=src python -m annotation.cli run    --dataset <dir> --providers <cfg.yaml> --out out/ [--workers N]
PYTHONPATH=src python -m annotation.cli review --episode out/<id>            # loopback review UI
PYTHONPATH=src python -m annotation.cli view   --episode out/<id>            # print labels
PYTHONPATH=src python -m annotation.cli export --episode out/<id> --out ds/  # LeRobot v2 (approved only)
PYTHONPATH=src python -m annotation.cli studio --root studio_data            # web app
```

Offline (no AWS/GPU), everything runs on the mock provider:

```bash
PYTHONPATH=src python -m annotation.cli run --dataset examples/pick_place --providers configs/mock.yaml --out out/
```

Example configs: `configs/mock.yaml`, `configs/bedrock.yaml` (GPT‑6 captions),
`configs/bedrock_full.yaml` (GPT‑6 segment + caption), `configs/cloud.yaml` (Qwen SageMaker + Batch reward).

## Data format — LeRobot v2

Input and output are **LeRobot v2** (matching `isaac-gr00t-on-aws`):
- **parquet** — per-frame rows incl. reward columns (`data/chunk-000/episode_000000.parquet`)
- **mp4** — camera views (main + wrist) under `videos/chunk-000/observation.images.<role>/`
- **`meta/`** — `info.json`, `tasks.jsonl` (captions), `episodes.jsonl`, `annotation_provenance.json`

## Deploy (cloud)

**Account-agnostic**, like every Physical AI Toolchain component: it deploys into whichever account
your credentials point at and discovers the shared **Foundation** stack via SSM `/physical-ai/*`
(no hardcoded ARNs; only `aws_region` / `environment` / `project_name` vars). Deploy Foundation in
the same account first.

```bash
cd infra && terraform init
AWS_PROFILE=<profile> terraform apply -var="aws_region=us-east-1" -var="environment=dev"
cd infra && terraform destroy   # teardown
```

Prototype with **Bedrock** (pay-per-call) + on-demand **Batch** so there is no standing cost;
move to a dedicated account with `environment=prod` for production (no code change). SageMaker
Processing/Batch job wiring and deployment guides are planned (see `.kiro/specs`).

## Tests

```bash
pip install -r requirements-dev.txt
pytest            # 50 tests, offline (fake clients/runners — no AWS)
```

## Spec

Requirements, design, tasks, and the architecture diagram:
[`.kiro/specs/robotics-data-annotation-pipeline/`](.kiro/specs/robotics-data-annotation-pipeline/)
and [`docs/`](docs/).

## License

Apache 2.0.
