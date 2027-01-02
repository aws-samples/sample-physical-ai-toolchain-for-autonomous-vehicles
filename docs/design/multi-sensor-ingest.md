# Design: multi-sensor ingest and NVIDIA NCore conversion

This record covers ROS bag and MCAP recordings, from the upload to an NVIDIA NCore sequence. The
`[stages.recordings] enabled` setting turns it on, and `pai config init` sets it. Each upload starts a billed Fargate
probe for each recording file and one recording job. For the steps, see
[Use your own data](../deploy-and-run.md#11-use-your-own-data).

## Design

### D1. Reader: rosbags with the built-in typestore

One library, rosbags (Apache-2.0), reads `.bag`, ROS 2 bags and MCAP, with the built-in typestore of the rig's
`ros_distro`. The jobs never use rosbags' `AnyReader`, because it generates Python from the definitions that a
recording embeds and runs it.

### D2. Streaming from S3

The jobs read S3 by ranges pinned to each object's `VersionId`, so the Fargate disk does not limit a recording and an
overwrite cannot mix versions. The probe refuses a file that it must read whole: an MCAP without a summary, an
unindexed ROS 1 bag, or a bag with `compression_mode: file`.

### D3. Rig file and file list, uploaded last

`rig.yaml` maps each topic to a sensor, because only the operator knows which is which. `pai data upload` sends it
last, after `upload.json`, which lists each file and its size, because a rig that arrives last does not prove a
complete upload. The job reads only the listed files.

### D4. Jobs in `PhysicalAiAutoIngest`, behind `[stages.recordings] enabled = true`

The probe runs on `QcQueue` (Fargate Spot, up to three retries after a reclaim). The recording, NCore, export and samples jobs run
on `RecordingQueue` (Fargate On-Demand) with one attempt, because a retry repeats hours of work
([limits](../limits.md#stages-14)). With the setting off, `pai data upload` refuses a recording.

### D5. One pass, outputs on one clock

The job reads the rig's topics once and gives each message one time, from the rig's `time` source (`header` or
`log`). It corrects no sync error, because the checks (D6, D7) measure them. Each camera becomes an H.264 mp4,
because Stage 3 takes video.

### D6. Drive state, checks and quarantine

Each run writes only into its own `run_id=<run>/` folder, and readers take the newest PASS run, so runs never mix
outputs. A finding on a `required` sensor or on the whole drive fails it, and most timing findings only warn.
`ncore_blockers` stop only NCore, because video needs no calibration or common clock.
The sensor offset check first subtracts the known delays (`known_delays_ms`): a lidar's sweep, and the delay of the
cameras that the clock check (D7) confirms.

### D7. Clock check: image rotation rate against gyro rate

The check correlates the gyro's rotation-rate magnitude with that of each camera with intrinsics, and of odometry,
over a lag in ±`clock_search_ms`. A magnitude is the same in every frame, so the check needs no extrinsics. A lag
above the limit warns and blocks NCore.

A drive that turns for less than `clock_min_excited_s` gets the warning `low_turning:<seconds>`: no camera clock can be
checked. It stays ready for NCore when the common delay of its cameras is at most `unconfirmed_delay_max_ms` and
explains their offset to the other sensors. A larger common delay, and a camera that differs from the others, still
block NCore or fail the drive. A gyro or a camera with missing data is not low turning: the offset then blocks NCore.

### D8. NCore converter

`write_sequence` in `scripts/ncore_write.py` writes the sequences of recordings, mono COLMAP and the dataset imports
without an NVIDIA converter. It calls the pinned `nvidia-ncore` writer in the order of the NVIDIA PhysicalAI-AV
converter, as NCore's data-conversion skill advises, and copies no NCore code. With anonymisation on, a passed camera
without its PASS `.anon.json` stops the conversion, so the job never reads an unblurred video.

### D9. Checks after conversion

The NCore job reads each sequence back with NCore's reader and loader at their defaults. It projects the first lidar
into a standstill and a moving frame of each camera, because a misfit at standstill points to calibration and one in
motion to timing. A failed read-back is a FAIL, which `pai data ncore-export` refuses.

### D10. GNSS georeference

The NCore job fits the antenna path of the odometry to the GNSS fixes, and only an `ok` fit adds
`world → world_global`. `georeference.json` stays in the NCore run and its export copy, never in `run.json` or the
lineage, because it locates the drive.

### D11. Run record and hand-off to the GPU side

`pai data ncore` runs the job's own checks first, so most refusals come before a billed job starts.
`pai data ncore-export --allow-unredacted` has the export job's role copy a PASS run to the same keys of the artifacts
bucket of `--region`, so your credentials never read the payload.

### D12. Data, licences and lifecycle

`extracted/…/cameras/` is always unblurred, as `raw/` is. The NCore runs and their copies are unblurred unless
anonymisation is on.
The recording job installs the PyAV wheel, whose FFmpeg bundles GPL x264, at job start, so it stays in your account
([licence notes](../../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)). `extracted/` and `ncore/` expire with
`raw/` after `[storage.lifecycle] raw_retention_days`, which has no default: without it, nothing expires. No job role
deletes, so each failed or superseded run keeps its storage until then.

## Interfaces and contracts

### Rig file

An unknown key is an error. A sensor ID is `[a-z][a-z0-9_]*`, and not `rig`, `world` or `world_global`.

```yaml
schema_version: 1
ros_distro: humble          # default noetic (ROS 1), humble (ROS 2)
rig_frame: base_link        # default; x forward, y left, z up, origin on the ground at the rear axle
time: header                # default; or log
transforms:                 # add to or replace /tf_static (ROS 2); for ROS 1, the whole tree; unit quaternions
  - {parent: base_link, child: gnss_antenna, xyz: [0.5, 0.0, 1.6], quat_xyzw: [0, 0, 0, 1]}
poses: odom                 # the odometry sensor; NCore needs it
vehicle_bbox: {centroid: [1.4, 0.0, 0.75], dim: [4.8, 1.9, 1.5]}   # the ego box (m)
sensors:                    # each: type, topic, rate_hz; optional required, frame, time
  camera_front_wide_120fov:
    type: camera
    topic: /camera/front/compressed
    rate_hz: 30
    intrinsics: /camera/front/camera_info   # or inline {model, width, height, fx, fy, cx, cy, k, p}
    rectified: false
    shutter: rolling_top_to_bottom          # default global; rolling needs readout_us and stamp
    readout_us: 30000
    stamp: end                              # start | middle | end
    ego_mask: true                          # reads raw/<drive>/masks/<camera_id>.png; default false
  lidar_top:
    type: lidar
    topic: /lidar/top/points
    rate_hz: 10
    point_time: {field: t, unit: ns, relative_to: header}   # unit ns | us | s; relative_to header | absolute
    deskewed: false                                          # true: left out of NCore
    intensity: {field: intensity, scale: 0.00392157}         # default scale 1.0; set it for 0–255
  gnss: {type: gnss, topic: /gnss/fix, rate_hz: 10, frame: gnss_antenna, required: false}
  odom: {type: odometry, topic: /odom, rate_hz: 50}
```

- `required` defaults to true for cameras and the `poses` sensor. A finding on another sensor only warns. `frame`
  defaults to the first message's `header.frame_id`. For odometry, it defaults to an `Odometry` message's
  `child_frame_id`, else to `rig_frame`.
- An inline `model` is `opencv-pinhole` (`k` up to six, `p` none or two), `opencv-fisheye` (`k` none or four, no
  `p`) or `ideal-pinhole` (no `k` or `p`).
- `type` is `camera` (`Image`, `CompressedImage`), `lidar` (`PointCloud2`), `imu` (`Imu`), `gnss` (`NavSatFix`) or
  `odometry` (`Odometry`, `PoseStamped`, `PoseWithCovarianceStamped`).

### Catalogue records

`pai data catalog import <file>` writes each record once, and refuses a record that differs. Times are ISO 8601 UTC,
in quotes. For `licences:`, see `containers/dataset_import/<source>.records.example.yaml`.

```yaml
sources:
  - source: own
    licence: the fleet's recordings
    pii: unredacted                 # unredacted | redacted | none
    private_places: false           # true: the blur cannot hide a place (a home)
    drive_id_format: opaque         # opaque | readable
    metadata_policy: date-only      # precise | date-only | month-only
    allowed_regions: [us-east-2]
    no_person_identifiable: false   # readable or precise needs true: they put the vehicle and time in shared keys
    neutral_names: false            # true: part-NNNN, dir-NN keys
    catalog_rig: false              # true: rig.yaml only from the mount
vehicles:
  - {vehicle_id: van01, platform: car}   # a pseudonym, never a VIN; optional geometry, vehicle_bbox
rig-revisions:
  - rig_id: kit
    rig_rev: 1
    poses: odom                     # optional: ros_distro, rig_frame, time, poses
    sensors:                        # the rig file's sensors, without intrinsics
      camera_front_wide_120fov: {type: camera, topic: /camera/front/compressed, rate_hz: 30}
      odom: {type: odometry, topic: /odom, rate_hz: 50}
calibrations:
  - calibration_id: kit-cal001      # <rig_id>-cal<NNN>; optional supersedes
    rig_id: kit
    rig_rev: 1
    kind: offline                   # online | offline
    valid_from: "YYYY-MM-DDThh:mm:ssZ"
    intrinsics: {camera_front_wide_120fov: /camera/front/camera_info}
    transforms: [{parent: kit_base, child: camera_front, xyz: [0.1, 0, 0], quat_xyzw: [0, 0, 0, 1]}]  # to the rig
mounts:
  - mount_id: kit-m001              # <rig_id>-m<NNN>: one revision on one vehicle
    rig_id: kit
    rig_rev: 1
    vehicle_id: van01
    start: "YYYY-MM-DDThh:mm:ssZ"   # end: closes the mount
    transforms: [{parent: base_link, child: kit_base, xyz: [0.5, 0, 1.6], quat_xyzw: [0, 0, 0, 1]}]  # to the vehicle
```

### Upload records: `upload.json`, the drive record and the private record

The upload writes the drive record `catalog/drives/<drive>.json` first. The files, `upload.json` and, last,
`rig.yaml` go to `raw/source=<src>/drive_id=<drive>/`, and the private record to `private/drives/<drive>.json`.
`pai data upload --help` gives the defaults of `--source` (`own`), `--calibration` and the drive ID.

### Verdict: `extracted/…/run_id=<run>/verdict.json`

It holds `verdict`, `reasons`, `warnings`, `ncore_ready` and `ncore_blockers`.

### Extraction layout: `extracted/<drive>/<run>/`

Only `rig.json`, `calibration.json` and `verdict.json` are readable.
