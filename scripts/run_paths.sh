#!/bin/bash
# =============================================================================
# run_paths.sh — the run folders and a drive's clip folder of stacks/layout.py for bash (source it)
#
# <bucket> is the layout's name of the bucket (restricted, datalake or artifacts). <run> is any reference that
# layout.parse_run_ref() reads. layout.py, not date(1), gives the dt of a ULID: macOS date has no -d @. The layout.py
# next to this file wins over stacks/layout.py of the checkout.
# =============================================================================
_PAI_RUN_PATHS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [ -f "$_PAI_RUN_PATHS_DIR/layout.py" ]; then
  LAYOUT_PY="$_PAI_RUN_PATHS_DIR/layout.py"
else
  LAYOUT_PY="$_PAI_RUN_PATHS_DIR/../stacks/layout.py"
fi

# -> runs/stage=<stage>/dt=<dt>/run_id=<id>/, the one folder where the runner roles write
pai_run_dir() {   # <bucket> <stage> <run>
  python3 -I "$LAYOUT_PY" run-folders "$1" "$2" "$3"   # one line, or exit 1 with the reason on stderr
}

# -> that folder if it holds an object (one LIST of one key). Exit 1 if not, 2 if <run> names no run of <stage>.
pai_find_run() {   # <bucket> <stage> <run> <s3-bucket>
  local p out
  p=$(pai_run_dir "$1" "$2" "$3") || return 2
  # JSON whatever the profile's output setting is. A failed call counts as no object.
  out=$(aws s3api list-objects-v2 --bucket "$4" --prefix "$p" --max-items 1 --page-size 1 --output json \
    2>/dev/null </dev/null) || return 1
  [[ "$out" == *'"Key"'* ]] || return 1
  printf '%s\n' "$p"
}

# Copies <file> of that folder to <dest> (one GET) and prints the folder. Exit 1 if it is not there, 2 as above.
pai_run_file() {   # <bucket> <stage> <run> <s3-bucket> <file> <dest> [<aws s3 cp option>…]
  local p
  p=$(pai_run_dir "$1" "$2" "$3") || return 2
  aws s3 cp "s3://$4/$p$5" "$6" --quiet "${@:7}" </dev/null 2>/dev/null || return 1
  printf '%s\n' "$p"
}

# -> the first clips/source=<source>/drive_id=<drive>/window=<L>s/ that holds an object, else exit 1
pai_drive_clips() {   # <s3-bucket> <drive>
  local w s p out
  [[ "$2" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$ ]] || { echo "run_paths.sh: $2 names no drive" >&2; return 1; }
  w=$(python3 -I "$LAYOUT_PY" layout.env | sed -n "s/^LAYOUT_WINDOW_SECONDS='\([0-9]*\)'$/\1/p")
  if [[ "$2" =~ ^[a-z0-9][a-z0-9-]{2,62}$ ]] && [ -n "$w" ]; then
    for s in $(aws s3api list-objects-v2 --bucket "$1" --prefix clips/source= --delimiter / \
                 --query 'CommonPrefixes[].Prefix' --output text 2>/dev/null </dev/null); do
      [[ "$s" =~ ^clips/source=[a-z0-9][a-z0-9-]{1,31}/$ ]] || continue
      p="${s}drive_id=$2/window=${w}s/"
      out=$(aws s3api list-objects-v2 --bucket "$1" --prefix "$p" --max-items 1 --page-size 1 --output json \
        2>/dev/null </dev/null) || continue
      if [[ "$out" == *'"Key"'* ]]; then
        printf '%s\n' "$p"
        return 0
      fi
    done
  fi
  echo "run_paths.sh: no clips of drive $2 in s3://$1/" >&2
  return 1
}

# Copies the deployed layout.py next to this file: a runner copies this file alone.
pai_layout_fetch() {   # <s3://…/scripts>
  # always a fresh copy: a shared HyperPod worker keeps its work folders from an earlier deploy
  aws s3 cp "${1%/}/layout.py" "$_PAI_RUN_PATHS_DIR/layout.py" --quiet </dev/null || return 1
  LAYOUT_PY="$_PAI_RUN_PATHS_DIR/layout.py"
}
