# Sourced by every job.slurm on the cluster. deploy.sh copies it into the run folder
# next to the code snapshot, so a run keeps the runtime it was submitted with.
#
# Expects ITS_ROOT and ITS_RUN_DIR (deploy.sh writes both into job.slurm). Provides
#     its_exec <cmd...>   run <cmd> inside its.sif, from /usr, with this run's code mounted
#     its_provenance      print what is running where, for the top of the log
#
# Optional knobs, set before sourcing:
#     ITS_EXTRA_BINDS="trained_models_sensitivity:/opt/trained_models_sensitivity"
#                         extra host:container pairs, host relative to ITS_ROOT; the host
#                         side is created if missing (singularity will not create it)
#     ITS_BIND_DATA=1     mount $ITS_ROOT/data over the image's /usr/data (only for data
#                         newer than the image; the proper fix is build_image.sh)
#     ITS_GPU=0           no --nv, for CPU-only jobs
: "${ITS_ROOT:?}" "${ITS_RUN_DIR:?}"
ITS_SIF=${ITS_SIF:-$ITS_ROOT/its.sif}
ITS_SINGULARITY=${ITS_SINGULARITY:-singularity}

cd "$ITS_ROOT"
mkdir -p "$ITS_ROOT/trained_models"

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export ITS_RUN_ID=$(basename "$ITS_RUN_DIR")

# A .sif is read-only and singularity only auto-mounts $HOME, /tmp, /proc, /sys, /dev and
# the working directory. The login environment points the caches at /mnt/beegfs and $HOME,
# neither writable from inside, so matplotlib and huggingface warn at import. Send them to
# node-local /tmp. The directories are created here because torch does not create its CUDA
# kernel cache recursively (without it every run re-JITs the same kernels), and keying the
# path on the job id keeps array tasks sharing a node out of each other's cache.
# TRANSFORMERS_CACHE is deliberately not set: it is deprecated in favour of HF_HOME.
ITS_CACHE=/tmp/its-${SLURM_JOB_ID:-$$}
mkdir -p "$ITS_CACHE"/mplconfig "$ITS_CACHE"/cache/torch/kernels "$ITS_CACHE"/hf
trap 'rm -rf "$ITS_CACHE"' EXIT
export MPLCONFIGDIR="$ITS_CACHE/mplconfig"
export XDG_CACHE_HOME="$ITS_CACHE/cache"
export HF_HOME="$ITS_CACHE/hf"

# The code snapshot replaces whatever the image has at /usr/<path>. packages/ is never
# mounted: the env has them installed editable from /usr/packages.
ITS_BINDS=(--bind "$ITS_ROOT/trained_models:/opt/trained_models")
for d in "$ITS_RUN_DIR"/code/*; do
    ITS_BINDS+=(--bind "$d:/usr/$(basename "$d")")
done
for b in ${ITS_EXTRA_BINDS:-}; do
    mkdir -p "$ITS_ROOT/${b%%:*}"
    ITS_BINDS+=(--bind "$ITS_ROOT/$b")
done
[ "${ITS_BIND_DATA:-0}" = 1 ] && ITS_BINDS+=(--bind "$ITS_ROOT/data:/usr/data")

ITS_NV=(--nv)
[ "${ITS_GPU:-1}" = 0 ] && ITS_NV=()

its_exec() {
    "$ITS_SINGULARITY" exec "${ITS_NV[@]}" "${ITS_BINDS[@]}" --pwd /usr "$ITS_SIF" "$@"
}

its_provenance() {
    echo "==== run      $ITS_RUN_ID"
    echo "==== code     $(cat "$ITS_RUN_DIR/provenance/git_sha")$([ -s "$ITS_RUN_DIR/provenance/uncommitted.diff" ] && echo ' + uncommitted changes, see provenance/uncommitted.diff')"
    echo "==== image    $("$ITS_SINGULARITY" inspect "$ITS_SIF" 2>/dev/null | grep 'its\.' | tr '\n' ' ')"
    echo "==== job      ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID} on $(hostname)"
    command -v nvidia-smi >/dev/null && [ "${ITS_GPU:-1}" != 0 ] \
        && echo "==== gpu      $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
    echo "==== started  $(date)"
}
