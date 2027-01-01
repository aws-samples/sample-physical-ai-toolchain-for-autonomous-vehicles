# Troubleshooting the desktop

Read this when a launch, connect, setup or image fails, or the desktop is gone. Each row is a read or a plan; the
operator runs any `start it:` line.

| Symptom | Diagnose with |
|---|---|
| `no desktop running` / the persistent desktop is stopped | `pai desktop status`; the launch plan with `--persist` |
| `install the Session Manager plugin first` | `session-manager-plugin --version` on the operator's computer |
| The local port is already in use | `lsof -nP -iTCP:8443 -sTCP:LISTEN`; `--local-port 9443` |
| `setup failed` or not finished | `pai desktop status`; `aws s3 cp s3://<artifacts-bucket>/desktop/logs/<instance-id>/desktop.log - \| tail -40` |
| No capacity at launch | other `--types`; `docs/runbooks/gpu-capacity-exhausted.md` |
| It disappeared, or a virtual session instead of the console | `docs/runbooks/desktop-not-reachable.md` |
| `desktop image` refuses | the plan's list: an app still running, `/mnt/cache` busy, an NGC image left |

`pai desktop logs` reads the log of a GUI app that `pai desktop open` started, not the setup log above.
