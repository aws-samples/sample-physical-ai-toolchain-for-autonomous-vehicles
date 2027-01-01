# Troubleshooting and limits of the desktop tools

Read this when a tool, the SSH path or an app on the desktop fails, or to check what the tools cannot do.

## Troubleshooting

- `pai desktop ssh` fails: `pai desktop status`; the `pai-desktop` skill and `docs/runbooks/desktop-not-reachable.md`.
- A tool says it is not installed: `pai-install <tool>`. FiftyOne needs local EBS (`~/.fiftyone`), not `/mnt/runs`.
- No run under `/mnt/runs`: the mount is read-only S3 Files. Check that the run exists with `pai runs list <stage>`.
- The app started but nothing is on the screen, or it takes no keys: its log in `~/.cache/pai-gui/` (`pai-gui`
  printed the path), or `pai desktop logs --app APP`. Click its window in the DCV tab.
- AlpaSim refuses a scene of your own (`INVALID_SCENE … no vehicle config`): the scene has no ego box. Plan again
  with `--ego-box` ([open-apps.md](open-apps.md)); `docs/nurec-alpasim-extras.md` §13.
- `pai-install cds` or `pai-cds up` stops on a GPU above compute capability 9.0 (`CDS_MAX_COMPUTE_CAP`), such as
  g7e: plan `pai desktop launch --types g6e.4xlarge --types g6.4xlarge --types g5.4xlarge`. Another failed start:
  read `~/pai-cds/logs/up-failed.log`.

## Limitations

- The GUI apps need the DCV session. They open on its screen (`pai desktop open`, `pai-gui`, the "Physical AI" menu),
  or in the operator's browser through `pai desktop app` (FiftyOne, ncore_vis and the CDS API only).
- `pai-fiftyone search` and Generate variants need the operator's own AWS profile or a dialog click.
- A desktop keeps the tools of its first launch until `pai desktop refresh` copies the deployed ones. A change to the
  session unit applies at the next start; the menus, the AlpaSim patches and DCV change only with a new launch.

## Details

`docs/desktop.md` (Tools, Open GUI apps from your computer, CDS, CVAT), `docs/autolabel.md` (FiftyOne review, MCAP),
`docs/alpasim-scene-edit.md`, `docs/design/desktop-search-and-labels.md`.
