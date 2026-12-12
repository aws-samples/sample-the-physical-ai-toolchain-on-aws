# Staged wheels

SimFoundry's `install_hunyuan.sh` (at the pinned commit) runs `pip install bpy==4.0
--extra-index-url https://download.blender.org/pypi/`. Two things broke that for image builds in AWS:

- **PyPI deleted `bpy` 4.0.** Since early December 2026, the oldest `bpy` on PyPI is 4.2.0. The cut-off
  proxy (`../scripts/pypi_cutoff_proxy.py`) can't serve files that no longer exist.
- **Blender's own index blocks AWS.** `download.blender.org` answers CodeBuild with a Cloudflare bot
  challenge ("Just a moment..."), so pip sees no files there either.

So the wheel is staged: `simfoundry-on-aws/scripts/stage_wheels.sh` downloads it from a workstation, checks
it against `SHA256SUMS`, and uploads it to the component bucket under `simfoundry/wheels/`.
`buildspec.yml` copies it back here and checks it again. The Dockerfile bind-mounts this folder into the
`hunyuan` env install with `PIP_FIND_LINKS`, so the unmodified installer finds `bpy==4.0` locally and the
wheel isn't added as an image layer.

`SHA256SUMS` pins the file downloaded on 2026-12-06 from Blender's official server (390,135,564 bytes,
built 2023-11-14; `bpy` is GPL-3.0). `*.whl` files here are git-ignored.
