# shellcheck shell=bash
# =============================================================================
# cli.sh — the name of the operator CLI (pipeline_cli/), for the hint lines
#
#   . bin/lib/cli.sh
#   echo "next: $(pai_cli) launch nurec --clip-id <uuid>"
#
# PIPELINE_CLI when the CLI started the script, else the [project.scripts] key of pyproject.toml that points to
# pipeline_cli, as pipeline_cli/core/repo.py cli_name.
# =============================================================================
_PAI_CLI_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)   # a cd after the source reads the same file

pai_cli() {
  if [ -n "${PIPELINE_CLI:-}" ]; then printf '%s\n' "$PIPELINE_CLI"; return 0; fi
  local name
  name=$(awk -v q="'" '
    /^\[/ { inside = ($0 ~ /^\[project\.scripts\][ \t]*$/); next }
    inside {
      line = $0; gsub(q, "\"", line)
      if (match(line, /^[ \t]*"?[A-Za-z0-9._-]+"?[ \t]*=[ \t]*"pipeline_cli[.:]/)) {
        key = line; sub(/^[ \t]*"?/, "", key); sub(/"?[ \t]*=.*/, "", key); print key; exit
      }
    }' "$_PAI_CLI_ROOT/pyproject.toml" 2>/dev/null)
  printf '%s\n' "${name:-python3 -m pipeline_cli}"
}
