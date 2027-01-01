# Runbook: retry NVIDIA Omniverse NuRec with the saved aux data

Use this runbook when `pai launch nurec` fails on EC2. A NuRec run first makes aux data (segmentation and masks), then
trains. If the run saved its aux data, a retry can use it, so that the GPU does not make it again. For a Batch run, see
[batch-job-failed.md](batch-job-failed.md).

## Symptom

`pai launch nurec` ends with `ERROR: nurec did not succeed`, or `pai runs watch nurec/<run-id>` ends with `exit=1`. The
log has a line of the table below.

## Cause

| Message | Fix |
|---|---|
| `INCOMPLETE: rc=… usdz=none`, `INCOMPLETE: training reached step …` | The training stopped early. Steps 1 to 3 |
| `FAIL: none of NRE_CONFIG=… exists in the NuRec run image` | Step 4 |
| `FAIL: no *.aux.* files under <AUX_S3>` | The `--aux-s3` folder has no aux data. Steps 1 and 3 |
| `No semantic segmentation data found` | Step 5 |
| `FAIL: clip download …` with a `403` | Accept the NVIDIA PhysicalAI-AV licence with the Hugging Face account of the token |
| `FAIL: the NuRec image … is not in ECR …` | Build the image with `pai cache fill --fill nurec` |

## Steps

1. Check that the failed run has aux data:

    ```bash
    pai runs logs nurec/<run-id> --tail | grep PHASE
    ```

    | The log has | Aux data |
    |---|---|
    | `aux saved: s3://…/aux/` | In that folder |
    | `aux: … saved by an earlier attempt` | In the `aux/` folder of this run |
    | `aux: reusing …` | In the folder or the run that the line names |
    | None of these | Not saved. Go to step 5 |

2. If the training ran out of time, set a longer `guard_min` under `[stages.nurec]`
   ([limits.md](../limits.md#changing-a-limit)), or give fewer `--epochs`. If a run with `--resume-ckpt` stopped early,
   leave that option out.

3. Run the failed command again and add `--aux-s3`. Keep `--clip-id` or `--dataset-s3`, `--cameras` and `--aux-args` as
   they were:

    ```bash
    pai launch nurec --clip-id <same-clip> --cameras <same-cameras> <the other options> --aux-s3 s3://<artifacts-bucket>/runs/stage=nurec/dt=<dt>/run_id=<run-id>/aux/
    ```

4. If the runner refused the config, read the configs that the image has:

    ```bash
    aws s3 cp s3://<artifacts-bucket>/runs/stage=nurec/dt=<dt>/run_id=<run-id>/configs.txt -
    ```

    Then run step 3 with `--nre-config <config>`. If the failed run saved no `aux/` folder, leave out `--aux-s3`.

5. If the aux data is bad or missing, make it again: run step 3 with `--no-aux-reuse` in place of `--aux-s3`. In later
   runs, give the `aux/` folder of this run with `--aux-s3`, or they can use the old aux data again.

6. Check that the new run has its scene:

    ```bash
    pai runs files nurec/<new-run-id> | grep 'artifacts/last.usdz'
    ```

## Prevention

- Choose `--epochs` so that the training ends before the billing guard.
