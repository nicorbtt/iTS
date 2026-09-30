FROM continuumio/miniconda3

# The image holds the environment and the data only. The code (src/, rebuttal/) is NOT
# baked in: every submission uploads an immutable snapshot of it to the cluster and
# bind-mounts it over /usr/src and /usr/rebuttal (see cluster/runtime.sh). So a code
# change never needs a rebuild -- only a change to environment.yml, packages/ or data/.

WORKDIR /usr

# No pip wheel cache in the layers: it only inflates the image by several GB.
ENV PIP_NO_CACHE_DIR=1

RUN conda install -n base -c conda-forge -y libgcc-ng libstdcxx-ng && \
	conda clean -afy

# packages/ must be copied before the env is created: environment.yml installs them
# editable (-e ./packages/...), so the env points at /usr/packages. Never bind over it.
COPY environment.yml .
COPY packages/ ./packages/

RUN conda env create -f environment.yml && \
	conda clean -afy

RUN conda run -n ilocglob Rscript -e "install.packages(c('smooth', 'forecast', 'nloptr'), repos='https://cloud.r-project.org')"

SHELL ["conda", "run", "-n", "ilocglob", "/bin/bash", "-c"]

# Data last: it changes more often than the environment, so a data update only rebuilds
# this layer.
COPY data/ ./data/

# Mount points for the code snapshot and the result trees. Singularity can only bind onto
# paths that exist in the image unless the cluster enables overlay, so create them here.
RUN mkdir -p /usr/src /usr/rebuttal /opt/trained_models /opt/trained_models_sensitivity

ENV PATH=/opt/conda/envs/ilocglob/bin:$PATH
ENV LD_LIBRARY_PATH=/opt/conda/envs/ilocglob/lib
ENV LD_PRELOAD=/opt/conda/envs/ilocglob/lib/libstdc++.so.6
ENV IS_DOCKER=1

# Provenance, readable on the cluster with `singularity inspect its.sif`.
ARG GIT_SHA=unknown
ARG BUILD_DATE=unknown
LABEL its.git_sha=$GIT_SHA its.build_date=$BUILD_DATE

ENTRYPOINT ["conda", "run", "--no-capture-output", "-n", "ilocglob"]
