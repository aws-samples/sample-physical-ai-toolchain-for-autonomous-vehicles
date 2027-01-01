# Runbook: move a deployment to the read-only shared cache

This runbook moves a deployment that used the writable shared cache to the read-only one. The runs then only read the
cached models and packages, and only `pai cache fill` writes them.

> **Data loss:** steps 3, 4 and 6 delete data. Run them yourself, not through a coding agent.

1. Set these values in `pai.toml`:

    ```toml
    [tools.cache]
    read_only = true

    [tools.cache-fill]
    enabled = true
    ```

    Then deploy from the data-lake region:

    ```bash
    pai infra deploy --all
    ```

    Read the result in each GPU region:

    ```bash
    aws ssm get-parameters --names /pai-auto/base/cache-mode /pai-auto/cache-fill/project-name --region <gpu-region> --query 'Parameters[].Value' --output text
    ```

    Check: the output shows `read-only` and a project name.

2. Wait until nothing uses the cache:

    ```bash
    pai status --regions <data-lake-region>,<gpu-region>
    pai cache status
    ```

    Check: no instance, HyperPod cluster or cache build runs, and no Batch job runs or is queued.

3. Stop the desktops, because they keep copies from the cache. First copy the files that you need from them.

    A desktop without `--persist` terminates, and its disk is deleted. It saves its checkout first:

    ```bash
    pai desktop stop
    ```

    A `--persist` desktop only stops. Get its checkout, then delete the desktop and its disk:

    ```bash
    pai desktop pull --iid <id>
    pai desktop terminate --iid <id>
    ```

4. In each GPU region, empty the cache, its fill markers and the cached images. Run the block again while images
   remain:

    ```bash
    aws s3 rm s3://<artifacts-bucket>/cache/ --recursive --region <gpu-region>
    aws s3 rm s3://<artifacts-bucket>/cache-fill/markers/ --recursive --region <gpu-region>
    for repo in pai-auto/cache/alpasim-base pai-auto/cache/alpasim-buildcache; do
      ids=$(aws ecr list-images --repository-name "$repo" --region <gpu-region> --max-items 100 --query 'imageIds[*]' --output json)
      [ "$ids" = "[]" ] || aws ecr batch-delete-image --repository-name "$repo" --region <gpu-region> --image-ids "$ids"
    done
    ```

    The bucket keeps the old versions of the cache files, which bill, until
    `[storage.lifecycle] artifacts_cache_noncurrent_days` deletes them.

5. Fill the cache again in each GPU region
   ([Fill the cache](../deploy-and-run.md#4-store-the-tokens-and-fill-the-cache)). A fill in a second GPU region also
   builds the data-lake side again.

    ```bash
    pai cache fill --force --region <gpu-region>
    ```

    Check: `pai cache status --build <id>` shows `SUCCEEDED` for each `started:` line.

    This fills the default models. Each run downloads a model that the cache lacks. `--models all` fills every model.

6. If you use a desktop image, make it again. Start a desktop without the old image:

    ```bash
    pai desktop launch --no-use-ami
    ```

    When it runs, make the image. This keeps only the newest two desktop images, and deletes the older ones:

    ```bash
    pai desktop image
    ```

To go back to the writable cache, remove `read_only = true` and deploy.
