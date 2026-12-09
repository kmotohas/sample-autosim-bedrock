#!/bin/bash
# Download the AutoSim results of one run and print the summary.
# Usage: scripts/fetch-results.sh <run-id> [--status]
set -euo pipefail
REGION="${AWS_REGION:-ap-northeast-1}"
STACK="${STACK_NAME:-AutoSimAeroStack}"
RUN_ID="${1:?run id}"
[[ "$RUN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || { echo "invalid run id" >&2; exit 2; }
BUCKET=$(aws cloudformation describe-stacks --region "$REGION" --stack-name "$STACK" \
  --query "Stacks[0].Outputs[?OutputKey=='DataBucketName'].OutputValue" --output text)
if [[ "${2:-}" == "--status" ]]; then
  aws s3 cp --region "$REGION" "s3://$BUCKET/runs/$RUN_ID/autosim/status.json" - 2>/dev/null \
    || aws s3 ls --region "$REGION" "s3://$BUCKET/runs/$RUN_ID/scenarios/" | wc -l | xargs echo "scenario files:"
  exit 0
fi
OUT="results/$RUN_ID"
mkdir -p "$OUT"
aws s3 sync --region "$REGION" --only-show-errors "s3://$BUCKET/runs/$RUN_ID/autosim/" "$OUT/autosim/"
aws s3 sync --region "$REGION" --only-show-errors "s3://$BUCKET/runs/$RUN_ID/dataset/" "$OUT/dataset/"
cat "$OUT/autosim/run/summary.md" 2>/dev/null || echo "summary.md not found yet"
echo
echo "viewer: autosim viz ui $OUT/autosim/run"
