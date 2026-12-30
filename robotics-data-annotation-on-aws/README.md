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

## Long videos (preprocessing)

One segmentation call over a long video sees too few frames to find action boundaries. For
videos longer than **16 s**, the pipeline follows the Flora data engine's approach instead:

1. **Windows.** The video is cut into overlapping windows. Each window has a central *core*
   and a *guard* band of context on both sides. `standard` profile: 16 s windows, 12 s core,
   2 s guards. `long` profile: 32 s windows, 24 s core, 4 s guards. Cores cover the video
   exactly once, and neighbouring windows share 4 s (standard) or 8 s (long).
2. **Per-window segmentation.** Frames are sampled at 4 Hz. Bedrock models get them packed
   into 4×4 contact sheets (a 16 s window becomes 4 images); SageMaker endpoints get the
   individual frames. The model reports actions that overlap the core, with `lo` / `ro` flags
   for actions that continue past the window's left / right edge.
3. **Stitching.** Fragments are clipped and checked against the flag contract, joined across
   windows using the flags and overlap, and each boundary is taken from the window whose core
   contains it. Boundaries no window observed keep the observed extent and are listed as
   unresolved.

The pipeline still exports one action per moment, so actions that overlap in time after
stitching are trimmed as before; each trimmed action is listed in the provenance.

Control it per run or in the run config (CLI flags win over the config):

```bash
PYTHONPATH=src python -m annotation.cli run ... --preprocess auto|always|never
PYTHONPATH=src python -m annotation.cli run ... --long-video-threshold 60 --window-profile long
```

```yaml
preprocess:
  mode: auto              # auto (by length) | always | never
  threshold_s: 16
  segmentation:
    profile: standard     # standard | long | custom (then set window_s, core_s, guard_s)
    sample_hz: 4
    merge_iou: 0.5        # tIoU at which two whole fragments count as the same action
    edge_tolerance_s: 0.5 # how close to a window edge a continuing action must end
    max_workers: 4        # windows segmented in parallel
```

The Studio's single-inference page has a **Long videos** option (auto / always / never); the
rest comes from the `--providers` config the Studio was launched with.

Every run records what happened under `preprocess` in `annotation.json` and
`meta/annotation_provenance.json`: whether it ran and why, the settings, window and fragment
counts, flag corrections, unresolved boundaries and trimmed concurrent actions.

**Cost:** each window is one model call. A 10-minute video is 50 calls with the standard
profile, 25 with the long profile, instead of 1.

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
PYTHONPATH=src python -m annotation.cli export --run out/ --out ds/          # all approved episodes, one dataset
PYTHONPATH=src python -m annotation.cli export --episode out/<id> --out ds/  # one approved episode
PYTHONPATH=src python -m annotation.cli formats --dataset <dir>              # detected format + valid outputs
PYTHONPATH=src python -m annotation.cli studio --root studio_data            # web app
```

Offline (no AWS/GPU), everything runs on the mock provider:

```bash
PYTHONPATH=src python -m annotation.cli run --dataset examples/pick_place --providers configs/mock.yaml --out out/
```

Example configs: `configs/mock.yaml`, `configs/bedrock.yaml` (GPT‑6 captions),
`configs/bedrock_full.yaml` (GPT‑6 segment + caption), `configs/cloud.yaml` (Qwen SageMaker + Batch reward).

## Data formats

`run --dataset` reads these input formats, detected from the files or set with `--format`:

| Input format | What it is | What the pipeline uses |
|---|---|---|
| `episode-json` | A folder per episode with an `episode.json` and its videos (see `examples/`) | The videos and the instruction |
| `lerobot` | A LeRobot v2 dataset (v2.0 or v2.1), plain or GR00T's flavour with `meta/modality.json`, for example GR00T's `demo_data/droid_sample` | Each episode's camera videos and task. Actions and state are copied to the output untouched. |

The input is checked before any model runs: missing or malformed `meta/` files, parquet row
counts that don't match `episodes.jsonl`, missing videos and unknown cameras are reported
together, and the run stops. LeRobot v3 is rejected with a pointer to GR00T's v3-to-v2 converter.

Models read one camera, the **primary camera**: the first non-wrist camera by default, or set
it with `--primary-camera`. For `episode-json`, the view marked `is_primary` is used.

`export` writes approved episodes as one dataset (`--run out/` for a whole run, `--episode` for
one). An output format is only offered when the input supports it:

| Output format | What you get | Available when |
|---|---|---|
| `lerobot` | LeRobot v2. For LeRobot input: a copy of the source episodes with label columns added. For `episode-json` input: frame rows generated from the labels at `--fps` (default 4), as before. | Always |
| `gr00t-lerobot` | `lerobot` plus `meta/modality.json` with the label column registered under `annotation`, so GR00T training reads it | The input is LeRobot with `action`, `observation.state` and `meta/modality.json` |

The default output keeps the input's own format: `gr00t-lerobot` for GR00T LeRobot input,
`lerobot` otherwise. Asking for an output the input can't support stops with the reason and
the valid choices; pass `--output-format` to `run` to check that before annotating.

```bash
python -m annotation.cli formats --dataset demo_data/droid_sample
# input: lerobot v2.1 (...)
# episodes: 3, 15 fps
# cameras: exterior_1_left, wrist_left (primary: exterior_1_left)
# actions: yes, state: yes, GR00T modality.json: yes
# output formats:
#   lerobot        valid
#   gr00t-lerobot  valid, default
```

For LeRobot input, every source column is kept and three are added:

| Column | Type | Meaning |
|---|---|---|
| `annotation.auto.subtask_description` | int64 | Index into `meta/tasks.jsonl` of the caption for the segment this frame is in. Frames outside every segment point at an empty task `""`. Rename with `--annotation-key`. |
| `reward.outcome` | float32 | Episode outcome score |
| `reward.process` | float32 | Progress score of the frame's segment |

Existing tasks keep their indices, so the source's `task_index` column stays valid; captions
are appended to `tasks.jsonl`. Episodes are renumbered from 0, because only approved episodes
are exported; `meta/annotation_provenance.json` maps each one back to its source episode.
`meta/stats.json` and `meta/relative_stats.json` are not copied: they describe the full
source dataset, and GR00T regenerates `stats.json` when training starts.

Not supported yet: LeRobot v3 input, RLDS (original DROID, Open X-Embodiment), Isaac Lab HDF5,
supplying your own `modality.json` for plain LeRobot input, and S3 datasets.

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
pytest            # offline (fake clients/runners, no AWS); frame tests need ffmpeg
```

## Spec

Requirements, design, tasks, and the architecture diagram:
[`.kiro/specs/robotics-data-annotation-pipeline/`](.kiro/specs/robotics-data-annotation-pipeline/)
and [`docs/`](docs/).

## License

Apache 2.0.
