#!/bin/bash
# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
# The M3 baseline runs (PLAN.md M3): 0.1.3 against this checkout (A/A while the runtime code is still 0.1.3, so
# every ratio is the noise floor) in the quiet machine state, then the constrained scenarios, then the spikes that
# need a server. Each suite writes bench/results/<suite>-<state>-<time>.json; this log goes to bench/results/.
# Needs: ≥ 10 GiB of RAM available (close other programs), AC power, the models listed in bench/suites.py.
#     bash bench/m3_baselines.sh ~/ComfyUI [suite ...]      # all suites, or only the named ones
set -u
COMFY=${1:?usage: m3_baselines.sh <ComfyUI path> [suite ...]}
shift
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
LOG=bench/results/m3-baselines-$(date +%Y%m%d-%H%M%S).log
ONLY=" $* "
run() {  # name, then run.py arguments
    local name=$1; shift
    if [ "$ONLY" != "  " ] && [[ "$ONLY" != *" $name "* ]]; then return; fi
    echo "===== $name: $* ($(date +%T))" | tee -a "$LOG"
    $PY bench/run.py --comfy "$COMFY" "$@" 2>&1 | grep --line-buffered -v -i xformers | tee -a "$LOG" | grep -E "^ +round|results:|failed|Error"
}
mkdir -p bench/results
if ! $PY bench/check_suites.py --comfy "$COMFY" >> "$LOG" 2>&1; then
    echo "a suite does not validate, see $LOG"
    exit 1
fi
run e2e-quick      --suite e2e-quick --rounds 3
run s1             --suite s1 --sides .
run s3             --suite s3 --sides .
run s3-ram4        --suite s3 --sides . --state ram4 --label ram4
run e2e-quick-ram4 --suite e2e-quick --rounds 3 --state ram4
run e2e-qwen       --suite e2e-qwen --rounds 3
run switch         --suite switch --rounds 3
run te             --suite te --rounds 3
run ltx            --suite ltx --rounds 3
run minimax        --suite minimax --rounds 3
run ltx-ram8       --suite ltx --rounds 2 --state ram8
# follow-ups after the first batch: exact S1 attribution, S3 under VRAM pressure, Gemma 4 12B on the CPU (on the GPU it
# runs out of VRAM in 0.1.3) and where that encode's time goes
run s3-vram        --suite s3-vram --sides .
run te-cpu         --suite te-cpu --rounds 2
run s1-te          --suite s1-te --sides .
echo "===== done ($(date +%T))" | tee -a "$LOG"
