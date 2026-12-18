#!/usr/bin/env bash
# Fail-closed SLURM runner for `venant` hillclimb evaluation on a 2x NVIDIA L40S + 32T EPYC SLURM cluster.
# Configure remote cluster coordinates via environment variables:
#   VENANT_HPC_HOST      Remote SLURM login host (default: hpc-login.example.org)
#   VENANT_HPC_USER      Remote cluster username (default: $USER or hpcuser)
#   VENANT_HPC_ROOT      Remote scratch root directory (default: /scratch/$VENANT_HPC_USER)
#   VENANT_HPC_FROZEN_PY Remote Python executable for evaluation (default: $VENANT_HPC_ROOT/venant/.venv/bin/python)
#   VENANT_RSYNC_CMD     Local rsync command or wrapper function (default: rsync)
# Operational contract:
#   - Uses local `river` helper + VENANT_RSYNC_CMD (never prints credentials).
#   - Fail-closed single bounded auth probe (zero retries on failure).
#   - Zero login-node computation: all CMake/CUDA compilation, CTest, and Python evaluation run inside SLURM.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HPC_HOST="${VENANT_HPC_HOST:-hpc-login.example.org}"
HPC_USER="${VENANT_HPC_USER:-${USER:-hpcuser}}"
HPC_ROOT="${VENANT_HPC_ROOT:-/scratch/${HPC_USER}}"
HPC_FROZEN_PY="${VENANT_HPC_FROZEN_PY:-${HPC_ROOT}/venant/.venv/bin/python}"
RSYNC_CMD="${VENANT_RSYNC_CMD:-rsync}"
MODE="compare"
BASELINE_PATH="${REPO_ROOT}/benchmarks/hillclimb/baseline_river_2xl40s_v1.json"
OUTPUT_PATH="${REPO_ROOT}/bench-results/hillclimb_river_latest.json"
QUICK_FLAG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
  --save-baseline)
    MODE="save-baseline"
    OUTPUT_PATH="$2"
    shift 2
    ;;
  --compare)
    MODE="compare"
    BASELINE_PATH="$2"
    shift 2
    ;;
  --output)
    OUTPUT_PATH="$2"
    shift 2
    ;;
  --quick)
    QUICK_FLAG="--quick"
    shift
    ;;
  *)
    echo "Unknown argument: $1" >&2
    echo "Usage: $0 [--compare <baseline.json>] [--output <out.json>] [--save-baseline <out.json>] [--quick]" >&2
    exit 2
    ;;
  esac
done

if [[ "${MODE}" == "compare" && ! -f "${BASELINE_PATH}" ]]; then
  echo "STOP: baseline file not found: ${BASELINE_PATH}" >&2
  exit 2
fi

# 1. Fail-closed local preflight (no auth attempt, never prints RIVER_PW)
VENANT_CHECK_RSYNC="${RSYNC_CMD}" zsh -ic '
  (( $+functions[river] )) || { print -u2 "STOP: river helper missing"; exit 2; }
  whence "${VENANT_CHECK_RSYNC}" >/dev/null || { print -u2 "STOP: ${VENANT_CHECK_RSYNC} helper/binary missing"; exit 2; }
  command -v sshpass >/dev/null || { print -u2 "STOP: sshpass missing"; exit 2; }
  [[ -n "${RIVER_PW:-}" ]] || { print -u2 "STOP: RIVER_PW not set"; exit 2; }
' >/dev/null

if ! nc -vz -G 5 "${HPC_HOST}" 22 >/dev/null 2>&1; then
  echo "STOP: ${HPC_HOST}:22 unreachable (check network route or VPN). Do not retry." >&2
  exit 2
fi

# 2. Single bounded authentication probe
AUTH_OUT="$(zsh -ic 'river "printf river-authenticated"' 2>&1 || true)"
if [[ "${AUTH_OUT}" != *"river-authenticated"* ]]; then
  echo "STOP: single River authentication probe did not return marker. Halting without retry." >&2
  exit 2
fi

# 3. Assemble immutable bounded local run bundle (< 3 MB, zero large caches)
GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short=10 HEAD)"
GIT_DIRTY="false"
if ! git -C "${REPO_ROOT}" diff --quiet || ! git -C "${REPO_ROOT}" diff --cached --quiet; then
  GIT_DIRTY="true"
fi
TS_UTC="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_ID="venant-hc-${TS_UTC}-${GIT_SHA}"
REMOTE_RUN_DIR="${HPC_ROOT}/venant/runs/${RUN_ID}"

STAGE_TMP="$(mktemp -d "${TMPDIR:-/tmp}/venant_river_bundle.XXXXXX")"
trap 'rm -rf "${STAGE_TMP}"' EXIT

mkdir -p "${STAGE_TMP}/code"
rsync -a \
  --exclude '/build*/' \
  --exclude '/bench-results/' \
  --exclude '/.venv/' \
  --exclude '/.git/' \
  --exclude '/.worktrees/' \
  --exclude '/.dgov/' \
  --exclude '/.ruff_cache/' \
  --exclude '/notes/' \
  --exclude '/paper/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  "${REPO_ROOT}/" "${STAGE_TMP}/code/"

if [[ "${MODE}" == "compare" ]]; then
  cp "${BASELINE_PATH}" "${STAGE_TMP}/baseline_in.json"
fi

EVAL_ARGS=(--platform cuda --build-dir "${REMOTE_RUN_DIR}/build" --output "${REMOTE_RUN_DIR}/outputs/river_2xl40s_eval.json")
if [[ "${MODE}" == "save-baseline" ]]; then
  EVAL_ARGS+=(--save-baseline "${REMOTE_RUN_DIR}/outputs/river_2xl40s_eval.json")
else
  EVAL_ARGS+=(--compare "${REMOTE_RUN_DIR}/baseline_in.json")
fi
if [[ -n "${QUICK_FLAG}" ]]; then
  EVAL_ARGS+=("${QUICK_FLAG}")
fi

cat >"${STAGE_TMP}/job.sbatch" <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=venant-2xl40s
#SBATCH --partition=LocalQ
#SBATCH --gres=gpu:l40s:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=00:12:00
#SBATCH --output=${REMOTE_RUN_DIR}/outputs/slurm-%j.out

set -euo pipefail
umask 077

export HOME="${HPC_ROOT}/slurm_home"
export PYTHONNOUSERSITE=1
export UV_CACHE_DIR="${HPC_ROOT}/.uvcache"
export UV_OFFLINE=1
export PATH="/usr/local/cuda/bin:${HPC_ROOT}/bin:\$PATH"

run_dir="${REMOTE_RUN_DIR}"
code_dir="\${run_dir}/code"
build_dir="\${run_dir}/build"
output_dir="\${run_dir}/outputs"
mkdir -p "\${output_dir}"
cd "\${code_dir}"

echo "START \$(date -u +%Y-%m-%dT%H:%M:%SZ) job=\${SLURM_JOB_ID:-unknown}"
nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total --format=csv

cmake -S "\${code_dir}" -B "\${build_dir}" \\
  -DCMAKE_BUILD_TYPE=Release \\
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build "\${build_dir}" --parallel 32

FROZEN_PY="${HPC_FROZEN_PY}"
export VENANT_DIRECT_PYTHON=1
export VENANT_SKIP_LINT=1
export VENANT_LIB="\${build_dir}/libvenant_c.so"
export PYTHONPATH="\${code_dir}/python:\${code_dir}"

set +e
"\${FROZEN_PY}" "\${code_dir}/benchmarks/hillclimb/evaluate.py" ${EVAL_ARGS[*]}
eval_rc=\$?
set -e

echo "\${eval_rc}" >"\${output_dir}/eval_exit_code.txt"
(
  cd "\${output_dir}"
  sha256sum ./river_2xl40s_eval.json ./eval_exit_code.txt >outputs.sha256
)
echo "DONE \$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=\${eval_rc}" >"\${output_dir}/_DONE"
exit 0
EOF

LOCK_SHA="$(shasum -a 256 "${REPO_ROOT}/uv.lock" | awk '{print $1}')"
SBATCH_SHA="$(shasum -a 256 "${STAGE_TMP}/job.sbatch" | awk '{print $1}')"

cat >"${STAGE_TMP}/CODE_MANIFEST.json" <<EOF
{
  "run_id": "${RUN_ID}",
  "submitted_utc": "${TS_UTC}",
  "repo_root": "${REPO_ROOT}",
  "git_commit": "${GIT_SHA}",
  "git_dirty": ${GIT_DIRTY},
  "uv_lock_sha256": "${LOCK_SHA}",
  "job_sbatch_sha256": "${SBATCH_SHA}",
  "mode": "${MODE}"
}
EOF

# 4. Stage once and submit once via SLURM
zsh -ic "river 'mkdir -p ${REMOTE_RUN_DIR}/outputs'" >/dev/null
STAGE_TMP_Q="${STAGE_TMP}"
REMOTE_DIR_Q="${REMOTE_RUN_DIR}"
zsh -ic "${RSYNC_CMD} -a --checksum --partial '${STAGE_TMP_Q}/' '${HPC_USER}@${HPC_HOST}:${REMOTE_DIR_Q}/'" >/dev/null

SUBMIT_RAW="$(zsh -ic "river 'printf JOBID_START:; sbatch --parsable ${REMOTE_DIR_Q}/job.sbatch; printf :JOBID_END'" 2>&1)"
JOB_ID="$(printf '%s' "${SUBMIT_RAW}" | tr -d '\r\n[:space:]' | sed -n 's/.*JOBID_START:\([0-9][0-9]*\):JOBID_END.*/\1/p')"

if [[ -z "${JOB_ID}" ]]; then
  echo "STOP: sbatch did not return an unambiguous numeric job ID. Output:" >&2
  echo "${SUBMIT_RAW}" >&2
  exit 2
fi

echo "[River 2xL40S] Submitted run_id=${RUN_ID} job_id=${JOB_ID}" >&2

# 5. Wait in bounded intervals (no tight polling) until SLURM job leaves squeue
MAX_CHECKS=24
SLEEP_S=15
FINISHED="false"
for ((chk = 1; chk <= MAX_CHECKS; chk++)); do
  sleep "${SLEEP_S}"
  SQ_RAW="$(zsh -ic "river 'printf SQ_START:; squeue -h -j ${JOB_ID}; printf :SQ_END'" 2>&1 || true)"
  SQ_BODY="$(printf '%s' "${SQ_RAW}" | tr '\n' ' ' | sed -n 's/.*SQ_START:\(.*\):SQ_END.*/\1/p')"
  if [[ -n "${SQ_RAW}" && "${SQ_RAW}" == *"SQ_START:"* && "${SQ_BODY}" != *"${JOB_ID}"* ]]; then
    FINISHED="true"
    break
  fi
done

if [[ "${FINISHED}" != "true" ]]; then
  echo "STOP: SLURM job ${JOB_ID} still active after $((MAX_CHECKS * SLEEP_S))s; inspect manually before resubmitting." >&2
  exit 2
fi

# 6. Retrieve bounded outputs once
LOCAL_OUT_DIR="${REPO_ROOT}/bench-results/river_hillclimb/${RUN_ID}"
mkdir -p "${LOCAL_OUT_DIR}" "$(dirname "${OUTPUT_PATH}")"
zsh -ic "${RSYNC_CMD} -a --checksum --partial --append-verify '${HPC_USER}@${HPC_HOST}:${REMOTE_DIR_Q}/outputs/' '${LOCAL_OUT_DIR}/'" >/dev/null
cp "${STAGE_TMP}/CODE_MANIFEST.json" "${LOCAL_OUT_DIR}/CODE_MANIFEST.json"

if [[ ! -f "${LOCAL_OUT_DIR}/river_2xl40s_eval.json" ]]; then
  echo "STOP: river_2xl40s_eval.json missing for job ${JOB_ID}. Check log at ${LOCAL_OUT_DIR}/:" >&2
  cat "${LOCAL_OUT_DIR}"/slurm-*.out >&2 || true
  exit 2
fi

cp "${LOCAL_OUT_DIR}/river_2xl40s_eval.json" "${OUTPUT_PATH}"
cat "${OUTPUT_PATH}"

EVAL_RC="0"
if [[ -f "${LOCAL_OUT_DIR}/eval_exit_code.txt" ]]; then
  EVAL_RC="$(tr -d '[:space:]' <"${LOCAL_OUT_DIR}/eval_exit_code.txt")"
fi
exit "${EVAL_RC}"
