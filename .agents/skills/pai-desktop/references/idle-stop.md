# Idle stop and hard limit

Read this when the operator asks why the desktop stopped or stays up, or wants other limits. The full page:
[docs/desktop.md "Idle and hard limits"](../../../../docs/desktop.md#idle-and-hard-limits).

## When the desktop shuts down

The desktop shuts down (terminates, or stops with `--persist`) in two cases:

- after `--idle-minutes` without a DCV connection while it is not busy (the idle stop);
- at `--hours` at most (the hard limit: 1–168, counted from the start). The hard limit is never off.

A failed setup ends the instance unless the launch had `--keep-on-fail`. Defaults: `IDLE_MINUTES=` and
`DESKTOP_HOURS=` in `bin/desktop.sh`.

## Change the limits

- `--no-idle-stop` keeps the desktop running while idle until its hard limit. It is the operator's choice: the
  desktop bills every hour.
- On a running desktop, `pai desktop launch` with `--no-idle-stop`, `--idle-stop`, `--idle-minutes N` or `--hours N`
  applies the change, and its plan says what. `--hours` then counts from the time of the command. The operator runs
  the plan's `start it:` line.
- On a stopped persistent desktop, the next `pai desktop launch --persist` applies the same flags at its start.
- `pai desktop status` shows the `limits:` line.
- Inside the desktop, `pai-extend <minutes>` moves the hard limit. It adds billed desktop time, so only the operator
  runs it.

## What counts as busy

Without a DCV connection, the idle stop waits while the desktop is busy:

- GPU use or load;
- an SSH session of `ubuntu`. A VS Code Remote-SSH window left open keeps the desktop up to the hard limit;
- `pai-keepalive <minutes>` (up to the hard limit; the operator runs it);
- a `pai desktop app` tab open in the operator's browser. For `cds`, only a request in progress counts.
