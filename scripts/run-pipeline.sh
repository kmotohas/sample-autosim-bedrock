#!/bin/bash
# Start one pipeline run: CFD sweep (AWS Batch array) -> AutoSim search (Claude on Bedrock).
# Usage: scripts/run-pipeline.sh [scenarios=48] [iterations=4] [effort=high] [seed=17]
set -euo pipefail
REGION="${AWS_REGION:-ap-northeast-1}"
STACK="${STACK_NAME:-AutoSimAeroStack}"
SCENARIOS="${1:-48}" ITERATIONS="${2:-4}" EFFORT="${3:-high}" SEED="${4:-17}"
ARN=$(aws cloudformation describe-stacks --region "$REGION" --stack-name "$STACK" \
  --query "Stacks[0].Outputs[?OutputKey=='StateMachineArn'].OutputValue" --output text)
RUN_ID="aero-$(date -u +%Y%m%d-%H%M%S)"
INPUT=$(printf '{"scenarios":%d,"iterations":%d,"effort":"%s","seed":%d}' "$SCENARIOS" "$ITERATIONS" "$EFFORT" "$SEED")
aws stepfunctions start-execution --region "$REGION" --state-machine-arn "$ARN" \
  --name "$RUN_ID" --input "$INPUT" --query executionArn --output text
echo "run id: $RUN_ID"
echo "watch:  aws stepfunctions describe-execution --region $REGION --execution-arn <arn above> --query status"
echo "status: scripts/fetch-results.sh $RUN_ID --status"
