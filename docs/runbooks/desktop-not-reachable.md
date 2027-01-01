# Runbook: GPU desktop not reachable

Use this runbook when you cannot reach the GPU desktop, or when it is gone. You reach it only through AWS Systems
Manager (SSM): do not open port 8443 or add an inbound rule ([ADR-001](../adr/ADR-001-no-public-ip-desktop.md)).

## Symptom

- `pai desktop connect` fails, or `https://localhost:8443` shows no desktop or asks for a login.
- `pai desktop launch` ends with `setup failed` or `setup not finished after 75 min`.
- The desktop is gone, or a persistent desktop does not come back.

## Cause

| What you see | Cause and fix |
|---|---|
| `install the Session Manager plugin first` | Install the plugin on your computer, from the link in the message |
| `localhost:8443 is already in use` | Close the other connection, or add `--local-port 9443` to `pai desktop connect` |
| The connection does not start | The instance is not `Online` in SSM. Step 2 |
| `setup failed`, `setup not finished after 75 min` | Step 3 |
| A login page, or no session | The token in the browser's URL is old. Step 4 |
| A virtual session in place of the console | Read the `diagnostics (console fallback)` lines of `desktop.log` (step 3) |
| `no desktop running` | The idle stop, the hard limit or a Spot reclaim ended it. Step 5 |
| A persistent desktop does not come back | Step 6 |
| `ssh pai-desktop` says `REMOTE HOST IDENTIFICATION HAS CHANGED` | Step 7 |

## Steps

1. Read the desktop's state and instance ID:

    ```bash
    pai desktop status
    ```

2. If the connection does not start, check that the instance is `Online` in SSM:

    ```bash
    aws ssm describe-instance-information --region <gpu-region> --filters Key=InstanceIds,Values=<instance-id> --query "InstanceInformationList[0].PingStatus" --output text
    ```

    If it is not, check its network. `pai status --region <gpu-region>` must count a NAT gateway. In your own VPC, the
    Network section of `pai preflight` names what is missing.

3. If the setup failed, read its log:

    ```bash
    aws s3 cp s3://<artifacts-bucket>/desktop/logs/<instance-id>/desktop.log - | tail -40
    ```

    The launch terminated the desktop, so launch again. If the setup failed on a desktop image, add `--no-use-ami`.

    With `--keep-on-fail`, the desktop is still there and bills until its hard limit. This command deletes it and its
    disk:

    ```bash
    pai desktop terminate --iid <instance-id>
    ```

4. If you see a login page or no session, close the old connection with Ctrl-C and run `pai desktop connect` again.
   If that does not help, list the sessions:

    ```bash
    pai desktop ssh -- sudo dcv list-sessions
    ```

    If the list is empty, restart the session, then connect again:

    ```bash
    pai desktop ssh -- sudo systemctl restart desktop-session
    ```

5. If the desktop is gone, launch another one. Set longer limits if you need them. It bills until a limit ends it:

    ```bash
    pai desktop launch --idle-minutes 60 --hours 12
    ```

    Get the work that the old desktop saved:

    ```bash
    pai desktop pull --iid <old-instance-id>
    ```

6. If a persistent desktop is stopped, start it:

    ```bash
    pai desktop launch --persist
    ```

    | What you see | Fix |
    |---|---|
    | `no capacity for …` | Add another type that its AZ offers, such as `--types g5.4xlarge`. You need the permission `ec2:ModifyInstanceAttribute` |
    | `did not report DESKTOP READY` | Start it with `--keep-on-fail`, which keeps it running and billing. Then read `pai desktop ssh -- journalctl -u desktop-session` |
    | `launching a new persistent desktop instead` | The disk of the old desktop bills until `pai desktop terminate --iid <old-instance-id>` deletes it |

    Always give `--iid` to `pai desktop terminate`: without it, the command deletes every persistent desktop and its
    disk.

7. If `ssh` warns about `~/.ssh/pai-desktop.known_hosts`, check that `pai desktop status` shows the instance that you
   expect. Then remove the old key:

    ```bash
    ssh-keygen -R pai-desktop -f ~/.ssh/pai-desktop.known_hosts
    ```

    If the warning names another file, put `Include ~/.ssh/pai-desktop.conf` at the top of `~/.ssh/config`.

8. Check: `pai desktop connect` prints `port forwarding until Ctrl-C …`, and the browser shows the desktop.

## Prevention

- To keep the disk when a limit ends the desktop, launch it with `--persist`. The disk bills while the desktop is
  stopped ([limits](../desktop.md#idle-and-hard-limits)).
- Make a [desktop image](../desktop.md#desktop-image-pai-desktop-image), so that later launches skip the package
  install.
