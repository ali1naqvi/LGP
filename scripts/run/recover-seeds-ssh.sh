#!/usr/bin/env bash
set -euo pipefail
usage='Usage: recover-seeds-ssh.sh [--submit] user@host /absolute/remote/LGP [family ...]'
mode=plan
if [[ ${1:-} == --submit ]]; then mode=submit; shift; fi
if (( $# < 2 )) || [[ $1 == -* || $2 != /* ]]; then echo "$usage" >&2; exit 2; fi
host=$1
repo=$2
shift 2
worker="$(dirname "$0")/recover_seeds.py"
printf -v command 'cd %q && ' "$repo"
if [[ $mode == submit ]]; then
    # Keep the exact worker used by this submission available to its array tasks.
    command+='mkdir -p experiments/seed_recovery/jobs && worker=$(mktemp experiments/seed_recovery/jobs/worker.XXXXXXXX) && cat > "$worker" && python3 "$worker" submit'
else
    command+='python3 - plan'
fi
for family in "$@"; do printf -v arg ' %q' "$family"; command+="$arg"; done
printf -v remote 'bash -lc %q' "$command"
ssh "$host" "$remote" < "$worker"
