#!/bin/bash
# cleanup.sh: the ExecStop of desktop-cleanup.service, so it runs at every stop, a Spot interruption too. It removes
# this launch's SSM secrets and saves the logs and the clone's work (desktop pull). No other stop path saves the work.
set -uo pipefail
. "${PAI_DESKTOP_LIB:-/opt/desktop/lib.sh}"
desktop_env_ok || exit 0
desktop_cleanup
