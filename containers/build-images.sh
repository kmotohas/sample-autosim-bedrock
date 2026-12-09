#!/bin/bash
# Run by CodeBuild (see infra/lib/autosim-aero-stack.ts). Builds each image once per IMAGE_TAG.
set -euo pipefail
: "${REGISTRY:?}" "${SOLVER_REPO:?}" "${RUNNER_REPO:?}" "${IMAGE_TAG:?}"
aws ecr get-login-password | docker login --username AWS --password-stdin "$REGISTRY"

build() {
  local repo="$1" dockerfile="$2" out
  if out=$(aws ecr describe-images --repository-name "$repo" --image-ids imageTag="$IMAGE_TAG" 2>&1); then
    echo "exists: $repo:$IMAGE_TAG"; return 0
  fi
  case "$out" in *ImageNotFoundException*) ;; *) echo "$out" >&2; return 1 ;; esac
  docker build --pull -f "$dockerfile" -t "$REGISTRY/$repo:$IMAGE_TAG" .
  docker push "$REGISTRY/$repo:$IMAGE_TAG"
}

build "$SOLVER_REPO" containers/cfd-solver/Dockerfile
build "$RUNNER_REPO" containers/autosim-runner/Dockerfile
