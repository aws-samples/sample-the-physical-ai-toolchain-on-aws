# openpi on AWS

Fine-tune Physical Intelligence's [π0.5](https://www.physicalintelligence.company/blog/pi05) vision-language-action model with [openpi](https://github.com/Physical-Intelligence/openpi) on AWS Batch, using the [LIBERO](https://libero-project.github.io/) Franka Panda manipulation dataset.

- **Training on AWS Batch:** LoRA fine-tuning of the `pi05_base` checkpoint on one NVIDIA L40S (`g6e.4xlarge`). Checkpoints are uploaded to Amazon S3 as they are saved.
- **Assets in Amazon S3:** the base checkpoint, tokenizer and dataset are staged once into the stack's data bucket, so jobs never download from outside AWS.

## Versions

| Component | Version |
|---|---|
| openpi | commit `215abfb` |
| Base model | `gs://openpi-assets/checkpoints/pi05_base` (12.4 GB) |
| Dataset | `physical-intelligence/libero` on Hugging Face at revision `a4336d5`, LeRobot v2.0, 1,693 episodes, 273,465 frames, CC-BY-4.0 |
| License | openpi code: Apache 2.0. π0.5 builds on PaliGemma; review the Gemma Terms of Use that openpi includes as `LICENSE_GEMMA.txt` before you use the weights |
| Python | 3.11.9 (uv) |

## Training config

`pi05_libero_lora` (in `pi_config.py`) is openpi's `pi05_libero` recipe with LoRA on the PaliGemma 2B backbone and the 300M action expert, EMA off, and batch size 32. openpi's full fine-tune needs more than 70 GB of GPU memory; LoRA needs more than 22.5 GB.

## Files

| File | Purpose |
|---|---|
| `stage-openpi-assets.sh` | Copies the base checkpoint, tokenizer and LIBERO dataset into `s3://<DataBucketName>/openpi/assets/`. Provisioning runs it in the `<stack>-openpi-assets` CodeBuild project; it skips when `openpi/assets/STAGED` exists |
| `pi_config.py` | Registers `pi05_libero_lora` with openpi's config registry |
| `pi_train.py` | Runs openpi's norm-stats and training scripts with those configs |
| `Dockerfile` | AWS Batch training image |
| `batch-train.sh` | Batch entrypoint: sync assets from S3, compute norm stats, train, upload checkpoints to `s3://<CHECKPOINT_BUCKET>/openpi/checkpoints/<JOB_ID>/` |
| `build-openpi-image.sh` | Builds the image and pushes it to `physical-ai/openpi:pi05-libero` in Amazon ECR |

## AWS Batch quick start

```bash
./stage-openpi-assets.sh   # once per account
./build-openpi-image.sh    # prints OPENPI_IMAGE_URI
```

Create a job definition with the image, command `["/opt/openpi-on-aws/batch-train.sh"]`, 16 vCPUs, 122880 MiB, 1 GPU, 16384 MiB shared memory, and `CHECKPOINT_BUCKET=<DataBucketName>`, and submit it to a `g6e.4xlarge` job queue. Set `NUM_TRAIN_STEPS` (default 30,000) and a job timeout that covers it.
