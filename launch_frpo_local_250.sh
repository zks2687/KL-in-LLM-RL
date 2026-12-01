#!/usr/bin/env bash
# Sequential train250 -> merge -> n16 evaluation for the two local-placement methods.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PROJECT_NAME=frpo-ktg-methods-250
export SUITE_ID=${SUITE_ID:-frpo-local-s250-20261126-v1}
export RUN_TAG=${RUN_TAG:-20261126-v1}
export EXPERIMENT_METHODS=frpo_local_loss,frpo_local_loss_tolerance
export EXECUTION_REVISION=${EXECUTION_REVISION:-r4}
METHOD=${1:-all}
[[ $# == 0 ]] || shift
case "$METHOD" in
  all|frpo_local_loss|frpo_local_loss_tolerance)
    exec bash "$ROOT/launch_methods_250.sh" "$METHOD" "$@" ;;
  *) echo 'Choose all, frpo_local_loss or frpo_local_loss_tolerance' >&2; exit 2 ;;
esac
