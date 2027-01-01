# Exit codes

Read this when a `pai` command or `pai runs watch` exits non-zero. A command's own codes are in its `--help`.

- `0`: done, or a plan that passed.
- `1`: refused by the CLI, or a failed AWS read (one masked line).
- `2`: usage error (also the scripts' precondition code).
- `130`: interrupted (the launcher got the Ctrl-C and ran its own cleanup).
- Any other code is the launcher's own, listed in the command's `--help`, for example `pai secrets set --help` or
  `pai infra teardown --help`.
- The checks (`pai setup`, `pai preflight`, `pai status`, `pai smoke`): `0` no FAIL, `10` everything skipped, `4` a
  FAIL, `2` a precondition missing.
- `pai launch alpasim-batch`: `3` the library is not PASS, or NO-GO against the baseline; `6` INCONCLUSIVE against
  the baseline.
- `pai runs watch` exits with the run's result: `0` succeeded, `1` any other end, `3` the reads failed, `124` still
  running at `--timeout`, `130` Ctrl-C. After `3`, `124` and `130` the run goes on: watch it again.
