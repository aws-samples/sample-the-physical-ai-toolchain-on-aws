# Plan: retire the `real2sim/` prototype

**Goal.** One Real2Sim component, `real2sim-on-aws/`, deployed only with Terraform, including in
us-west-2. Afterwards there's no `real2sim/` folder, no CloudFormation stack `real2sim`, and no
PR-built `simfoundry` images. A single Deadline Cloud job turns a video into a validated Isaac Sim USDA
package.

**Starting point (2026-12-07):**

| What | Where | State |
|---|---|---|
| `real2sim/video_to_sim/` (uploaded-video reconstruct bundle + `scripts/export_for_isaac.py`) | repo | used by README step 6.3 |
| `real2sim/isaac_check/` (settle-check bundle + `scripts/compose_simfoundry_scene.py`) | repo | used by README step 6.4; needs a hand-edited `Target` list |
| `real2sim/infra/` (CloudFormation + `deploy.sh`), prototype README, `PLAN-real2sim-on-aws.md` | repo | reference only |
| CloudFormation stack `real2sim`: farm `farm-a182…`, queue, GPU fleet (max 4), monitor `real2sim`, roles, CodeBuild `real2sim-images` | us-west-2 | idle; holds the region's 4-GPU Deadline quota |
| Retained by that stack: ECR `simfoundry` (3 tags, about 55 GiB) and its job attachments bucket | us-west-2 | about $5.50 a month |
| Terraform `default` workspace: ECR `physical-ai/real2sim`, bucket, CodeBuild (`enable_deadline=false`) | us-west-2 | image `9e34ebe-r1` |
| Terraform `use1` workspace: the full stack (21 resources) | us-east-1 | validated end to end |
| Secret `real2sim/hf-token` (replicated to us-east-1) | outside both stacks | keep |

---

## Phase A: bundles and tools into `real2sim-on-aws/` (repo only)

**A1. Move the helpers into the image, and keep them testable**

| From | To |
|---|---|
| `real2sim/isaac_check/scripts/compose_simfoundry_scene.py` | `containers/real2sim/real2sim_tools/compose.py` |
| `real2sim/video_to_sim/scripts/export_for_isaac.py` | `containers/real2sim/real2sim_tools/export.py` |
| The SimFoundry-specific settle-check code in `isaac-sim-on-aws/astra-scene/astra_scene_to_isaac.py` | `containers/real2sim/real2sim_tools/settle_check.py` |

- The Dockerfile's `app` stage copies `real2sim_tools/` to `/opt/real2sim/tools`. Then the job steps
  need no `PATH` parameters pointing outside the bundle (the CLI rejects those), and no second upload of
  the scene.
- `astra_scene_to_isaac.py` returns to its original Blender-only form (D1).
- New pytest suites in `containers/real2sim/tests/`, using a tiny USD fixture made with `usd-core`:
  `compose` (poses, quaternion order, relative paths), `export` (USDA conversion, OmniPBR rebinding,
  dependency check), and `settle_check`'s helper functions.

**A2. Support-aware settle check** (in `settle_check.py`). Before the drop test, find objects whose
collider bounds sit on top of the target: horizontal overlap, with their bottom within 1 cm of the
target's top. If there are any, the target is a *support*. Run it with `--drop-height 0` and pass it on
pose offset and slide alone, and record `"support_for": [...]` in its report. This fixes the false
failure on Fruits' black mat.

**A3. New bundle `real2sim-on-aws/job_bundles/video_to_usda/`**

| Step | Host | Does |
|---|---|---|
| `Reconstruct` | GPU, 120,000 MiB | SimFoundry pipeline A + C on the uploaded `Video`. Same steps as today's `video_to_sim`, with `TORCHINDUCTOR_COMPILE_THREADS=1` |
| `Export` | same worker (`dependsOn` Reconstruct) | `/opt/real2sim/tools/export.py` in the `usd` env, writing `OutputDir/<scene>_isaac/` |
| `Validate` | same worker (`dependsOn` Export) | Lists the objects from `s13_usd/objects`, runs `settle_check.py` on each in one task, and writes `reports/<object>.json` plus `summary.json` (pass rate, failures). The task fails only if the pass rate is below `MinPassRate` (default 0.9) |

Parameters: `DockerImage`, `Video`, `SceneName`, `SecretId`, `Segmenter`, `ImgIdx`, `MinPassRate`,
`DropHeight`, `OutputDir`.

**A4. Keep two single-purpose bundles, renamed and moved**
- `real2sim/video_to_sim/` → `real2sim-on-aws/job_bundles/reconstruct/` (Reconstruct only, for debugging pipeline A).
- `real2sim/isaac_check/` → `real2sim-on-aws/job_bundles/validate_assets/`. It re-validates an
  existing scene folder, finds its objects automatically (no `Target` list), and uses `settle_check.py`.

**A5. Rebuild the image as `9e34ebe-r2`.** This adds `real2sim_tools/` and bakes in
`TORCHINDUCTOR_COMPILE_THREADS=1`. Build from GitHub in us-east-1, about 2 h and $27.

**Gate A** (on the **us-east-1** Terraform farm, so the prototype is untouched until it passes):
1. `verify` + `smoke_test` on `9e34ebe-r2`.
2. `video_to_usda` on Fruits: **7/7 objects pass**, the mat via the support rule.
3. `video_to_usda` on `bottle.mp4` and `rubikcube.mp4`: the jobs succeed. The cube's invented cup is
   reported, and it may fail validation, which is expected.
4. `validate_assets` on a downloaded Fruits scene gives the same result as step 2.
5. All unit tests, `openjd check` on every template, `terraform validate`, and the buildspec type check.

## Phase B: us-west-2 moves from CloudFormation to Terraform (needs your confirmation)

**B1. Preserve what you use from the stack**
- Add an optional **`awscc_deadline_monitor`** (with its role) to `deadline.tf`, controlled by
  `monitor_name` and `identity_center_instance_arn`, so the `real2sim` monitor URL can be recreated.
- Add farm membership for an Identity Center user (`monitor_user`) to README step 5. Terraform doesn't
  manage it; it's a CLI step.
- Note the jobs' history: job records are deleted with the farm. Their outputs stay in S3 and in
  `real2sim/*/output/` locally.

**B2. Delete the stack.** First check that no jobs are running and the fleet has 0 workers, then:
```bash
aws cloudformation delete-stack --region us-west-2 --stack-name real2sim
aws cloudformation wait stack-delete-complete --region us-west-2 --stack-name real2sim
```
This removes the farm, queue, fleet, association, monitor, roles and the CodeBuild project
`real2sim-images`, and frees the 4-GPU Deadline quota. The queue environment goes with the queue.

**B3. Delete what the stack retained**
- The ECR repository `simfoundry` and its three tags, about 55 GiB: `aws ecr delete-repository --force`.
- The job attachments bucket `real2sim-jobattachmentsbucket-uxswga4lshj6`: empty it, then delete it.
- The log groups `/aws/codebuild/real2sim-images` and `/aws/deadline/farm-a182…/*`.

**B4. Deploy the Terraform farm in us-west-2** (`default` workspace): `enable_deadline=true`,
`source_type=GITHUB`, and optionally the monitor. Then stage the wheel (already done), and build or
point at `9e34ebe-r2`. A build here costs another $27 and 2 h; the alternative is ECR replication from
us-east-1.

**Gate B** (us-west-2): `verify`, `smoke_test`, and `video_to_usda` on Fruits, all passing. If you
re-created the monitor, it shows the new farm.

**Rollback:** until B2, nothing is lost. After B2, `real2sim/infra/real2sim-stack.yaml` still exists in
git history (`git show <sha>:real2sim/infra/real2sim-stack.yaml`).

## Phase C: delete `real2sim/` (repo)

1. **Carry over the content.**
   - Into `real2sim-on-aws/README.md`: prototype results and lessons (bottle, cube, capture tips,
     transparent objects, invented objects, scale and mass), the cost table, and the troubleshooting
     rows not already there.
   - Into `real2sim-on-aws/docs/`: `PLAN-real2sim-on-aws.md` and this plan, as history.
2. **Update the references.** In README steps 3–6, replace `../real2sim/video_to_sim` and
   `../real2sim/isaac_check` with `job_bundles/video_to_usda`, `reconstruct` and `validate_assets`. Update
   the "What's here" table, the `NOTICE` paths, and the `.gitignore` entries (`real2sim/*/output/`).
3. `git rm -r real2sim/`, then check that nothing still refers to it:
   `grep -rn 'real2sim/' -- . ':!real2sim-on-aws'` returns nothing.
4. **Gate C:** check README links (`scripts/check_markdown_links.py`, if the repo's checker covers new
   files), `openjd check` on all bundles, `terraform validate`, and the unit tests.

## Phase D: wrap up

- Update the PR branch with phases A–C. The PR isn't open yet, so it ships as one PR.
- Decide on the us-east-1 test deployment: keep it, or tear it down with `terraform destroy` after
  deleting its ECR image. D3.
- Memory and README status lines: the prototype is retired, and the dates are recorded.

---

## Decisions needed

| # | Decision | Recommendation |
|---|---|---|
| D1 | Revert `astra_scene_to_isaac.py` to Blender-only, and keep the SimFoundry settle check only in `real2sim_tools/` | **Yes**: it keeps `isaac-sim-on-aws` unchanged by this PR |
| D2 | us-west-2 image after B2: rebuild there, or replicate `9e34ebe-r2` from us-east-1 | **Rebuild from GitHub**: it also exercises the build in the second region ($27, 2 h) |
| D3 | The us-east-1 test deployment after Gate B | Tear down, to save about $5 a month, or keep as a second region |
| D4 | Bundle name: `video_to_usda` or `real_to_usda` | `video_to_usda` (says what goes in) |

## Effort and cost

| Phase | Work | Wall-clock | AWS cost |
|---|---|---|---|
| A | About 1–1.5 days of code and tests; image r2 | about 2 h build + 4 h Gate A runs | about $27 + $10–15 GPU + Bedrock |
| B | About 1 h, plus your confirmation for deletions | about 2 h build (D2) + 2.5 h Gate B | about $27 + $5 GPU; then **saves about $5.50 a month** (simfoundry ECR) |
| C | About 2–3 h | — | — |

**Needs your explicit confirmation when we get there:** deleting the CloudFormation stack (B2); deleting
the `simfoundry` ECR repository, the retained bucket and the log groups (B3); tearing down us-east-1 (D3).
