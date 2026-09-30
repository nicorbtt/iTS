---
name: rebuild-image
description: Rebuild the project's Docker image (environment + patched packages + data, no code), ship it to the cluster and convert it to its.sif. Use when environment.yml, packages/, data/ or the Dockerfile changed, when deploy.sh warns the image is stale, or when the user asks to rebuild/update the docker/singularity image. Not needed for code changes.
---

# Rebuild the cluster image

Code (`src/`, `rebuttal/`) is not in the image, so only rebuild when one of these changed:
`environment.yml`, `packages/`, `data/` or `Dockerfile`. For code changes, use the
`run-experiment` skill.

1. Say which inputs changed and why a rebuild is needed. The build plus upload takes a
   long time and moves several GB, so **confirm with the user before starting**.
2. Check that Docker is running locally (`docker info`). Optionally run
   `cluster/build_image.sh --no-upload` first to confirm the Dockerfile builds.
3. Run `cluster/build_image.sh` (in the background, since it is long). It:
   - builds for `linux/amd64` with the git sha and build date as labels,
   - streams the image to the cluster (`docker save | pigz | ssh`),
   - runs `singularity build` into `its.sif.new`, keeps the old image as `its.sif.prev`,
     swaps the new one in with `mv` (running jobs keep the file they opened), and
   - stamps `cluster/.image_built`, which `deploy.sh` compares the inputs against.
4. Report the labels printed at the end (`its.git_sha`, `its.build_date`).

If `singularity build` fails on the login node (memory limits or policy), the tar is
left at `$ITS_ROOT/iTS.tar`. Tell the user and propose running the conversion through
`srun` rather than retrying blindly.

Rules for editing the image:
- The build context is an allow-list (`.dockerignore`). Anything new the image needs
  must be added there explicitly.
- `packages/` is installed editable from `/usr/packages`. Never bind-mount over it.
- Keep `data/` as the last big `COPY`, so data updates only rebuild that layer.
