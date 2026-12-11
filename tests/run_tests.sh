#!/usr/bin/env bash
# Run every test from a scratch directory (tests write temporary files). Usage: bash tests/run_tests.sh [name ...]
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(dirname "$HERE")"
# Some tests start sibling scripts by bare file name, so run them in a scratch folder where every source file is linked flat.
PY="${PYTHON:-python}"; W="$(mktemp -d)"; cd "$W" || exit 1
[[ -d "$ROOT/4_synthetic/animations" ]] && cp -r "$ROOT/4_synthetic/animations" .
[[ -f "$ROOT/4_synthetic/bank/reference_bank.npz" ]] && cp "$ROOT/4_synthetic/bank/reference_bank.npz" .
for f in "$ROOT"/1_core_pipeline/*.py "$ROOT"/2_lift3d/*.py "$ROOT"/3_utilities/*.py "$ROOT"/4_synthetic/*.py "$HERE"/test_*.py; do cp "$f" .; done
if [[ $# -gt 0 ]]; then TESTS=("$@"); else TESTS=($(cd "$HERE" && ls test_*.py | sed 's/\.py$//')); fi
pass=0; fail=()
for t in "${TESTS[@]}"; do
  t="${t%.py}"; printf "%-22s" "$t"
  if out="$("$PY" "$t.py" 2>&1)"; then echo "ok   $(echo "$out" | tail -1 | cut -c1-70)"; pass=$((pass+1)); else echo "FAIL $(echo "$out" | tail -1 | cut -c1-90)"; fail+=("$t"); fi
done
echo; echo "passed $pass, failed ${#fail[@]} ${fail[*]:-}"; rm -rf "$W"; [[ ${#fail[@]} -eq 0 ]]
