#!/bin/bash

# Check the setup of compositional GASWAT runs through Flow using small decks.
set -euo pipefail

while getopts "e:i:r:" OPT; do
  case "${OPT}" in
    e) SIMULATOR=${OPTARG} ;;
    i) INPUT_DATA_PATH=${OPTARG} ;;
    r) RESULT_PATH=${OPTARG} ;;
    *) exit 1 ;;
  esac
done

if [[ -z ${SIMULATOR:-} || -z ${INPUT_DATA_PATH:-} || -z ${RESULT_PATH:-} ]]; then
  echo "Usage: $0 -e simulator -i input-directory -r results" >&2
  exit 1
fi

# Run a deck and require a message in its log, whether or not the run
# completes: until the initial state supports GASWAT, a run stops after setup.
expect_message()
{
  local name=$1 expected=$2
  local case_path="${RESULT_PATH}/${name}"
  mkdir -p "${case_path}"
  "${SIMULATOR}" "${INPUT_DATA_PATH}/${name}.DATA" --output-dir="${case_path}" \
      < /dev/null > "${case_path}/flow.log" 2>&1 || true
  if ! grep -Fq "${expected}" "${case_path}/flow.log"; then
    cat "${case_path}/flow.log"
    echo "${name}: missing '${expected}'" >&2
    return 1
  fi
}

expect_failure()
{
  local name=$1 expected=$2
  local case_path="${RESULT_PATH}/${name}"
  mkdir -p "${case_path}"
  if "${SIMULATOR}" "${INPUT_DATA_PATH}/${name}.DATA" --output-dir="${case_path}" \
      < /dev/null > "${case_path}/flow.log" 2>&1; then
    echo "${name}: unsupported input was accepted" >&2
    return 1
  fi
  if ! grep -Fq "${expected}" "${case_path}/flow.log"; then
    cat "${case_path}/flow.log"
    echo "${name}: expected input validation error" >&2
    return 1
  fi
}

# The deck runs on the simulator without a water phase, with the aqueous
# phase as the liquid phase of the equation of state.
expect_message COMP_GASWAT_SETUP \
  'GASWAT: the liquid phase of the equation of state is the aqueous phase, with component H2O as water and a salinity of 1 mol/kg'

expect_failure COMP_GASWAT_AQUIFER 'Aquifers are not supported with GASWAT'
expect_failure COMP_GASWAT_HYSTERESIS 'Hysteresis is not supported with GASWAT'
