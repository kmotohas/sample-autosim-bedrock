#!/bin/bash
# Run by the x86_64 CodeBuild project NnImageBuild. Builds the CUDA image once per IMAGE_TAG.
set -euo pipefail
: "${REGISTRY:?}" "${NN_REPO:?}" "${XLB_REPO:?}" "${IMAGE_TAG:?}"
source "$(dirname "$0")/build-images.sh" --functions-only
build "$NN_REPO" exp_nn/Dockerfile exp_nn
if [[ -f sim_xlb/Dockerfile ]]; then build "$XLB_REPO" sim_xlb/Dockerfile .; fi
