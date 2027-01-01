# Runbook: NVIDIA AlpaSim custom driver (plugin) fails

Use this runbook when `pai launch alpasim --driver-plugin …` is refused before the launch, or stops on the instance.
If the simulation fails after the plugin checks, see
[alpasim-own-scene-failures.md](alpasim-own-scene-failures.md). `--backend batch` does not run plugins.

## Symptom

- The plan prints `ERROR: …`, or the execution fails with `InvalidInput: alpasim: …`.
- The runner log (`pai runs logs alpasim/<run-id>`) ends with a `FAIL` line.
- The run ends with `SUCCESS`, but the log has `WARNING:` lines.

## Cause

The plugin, its configs or its options break the
[plugin contract](../nurec-alpasim-extras.md#contract-for-plugin-authors). The message names the file or the rule:

| Message (abridged) | Fix |
|---|---|
| `DRIVER_PLUGIN needs DRIVER_PLUGIN_SHA256` | Give the `sha256sum` of the wheel with `--driver-plugin-sha256` |
| `… has sha256 <x>, not …` | Correct the sha256 (step 1). If the file changed, upload it as in step 3 |
| `no driver weights under …`, `must be under s3://<artifacts-bucket>/models/alpasim/` | Upload the files under `models/alpasim/<plugin>/`, with no `+`, `!`, `//` or `..` in the key |
| `… do not install in alpasim-base`, `the plugin overlaps alpasim-base`, `the wizard rejects the plugin driver config` | Fix the item that the message names, or that the log shows above it |
| `is a built-in AlpaSim driver config` | Give the name of the plugin's own `driver/<name>.yaml` with `--driver` |
| `a driver from a plugin needs DRIVER_PLUGIN`, `is not a built-in driver` | Give `--driver-plugin` and `--driver-plugin-sha256` with `--driver <name>` |
| `cannot block IMDS …` | Run on the AMI of the AlpaSim launch template, without host network |
| `… differs from this checkout`, `FAIL: unknown DRIVER=…` | Step 2 |
| `WARNING: post_eval <name>: …` | Read the log above the line. The hook must write the JSON to its `--out` path |
| `… no time left before the billing guard` | Set a longer `guard_min` under `[stages.alpasim]` ([limits.md](../limits.md#changing-a-limit)) |
| `rollout video … not uploaded`, `… symbolic link` | Do not write into `rollouts/` from the plugin. Keep each video under 1 GiB, and all under 8 GiB |

## Steps

1. If the message names a sha256, read the S3 checksum of the wheel:

    ```bash
    aws s3api head-object --bucket <artifacts-bucket> --key models/alpasim/<plugin>/<file>.whl --checksum-mode ENABLED --query '[ContentLength,ChecksumSHA256,ChecksumType]'
    ```

    If `ChecksumType` is `FULL_OBJECT`, convert the base64 checksum to hex:

    ```bash
    python3 -c 'import base64,sys; print(base64.b64decode(sys.argv[1]).hex())' <ChecksumSHA256>
    ```

    Check: the hex value equals the sha256 that you gave. If the checksum is missing or `COMPOSITE`, you cannot compare
    it here: the instance checks the sha256 when it downloads the wheel.

2. If the deployed scripts differ from your checkout, deploy them:

    ```bash
    pai infra deploy PhysicalAiAutoBase
    ```

3. Apply the fix of the first `FAIL` or `ERROR` line. Upload a changed file into a new folder under
   `models/alpasim/<plugin>/`, or build the wheel with a new version
   ([upload commands](../nurec-alpasim-extras.md#operator-upload-and-run)). Use its new sha256 in the launch.

4. Start the launch again with the corrected options:

    ```bash
    pai launch alpasim --driver-plugin s3://<artifacts-bucket>/models/alpasim/<plugin>/<file>.whl --driver-plugin-sha256 <sha256> --driver <name> <the other options>
    ```

    Check: the log shows `driver plugin: config and import check passed`, then `SUCCESS: simulation completed`.

## Prevention

- Upload each changed file as in step 3. Never replace an object whose sha256 a launch names.
- Deploy `PhysicalAiAutoBase` after each change to `scripts/`.
