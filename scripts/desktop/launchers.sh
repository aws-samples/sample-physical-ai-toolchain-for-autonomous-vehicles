#!/bin/bash
# =============================================================================
# launchers.sh <user> <repository path>: make the Xfce launchers and the "Physical AI" menu. Run it as root.
# Run commands go through pai-run: a plan first, then Start in a dialog.
# =============================================================================
set -uo pipefail
U="${1:?user}"; REPO="${2:?repo}"
UH=$(getent passwd "$U" | cut -d: -f6)
APPS=/usr/share/applications
rm -f "$APPS"/pai-*.desktop

# <id> <name> <Exec> <icon> [<comment>] [<terminal: true/false>]
L() {
  cat > "$APPS/pai-$1.desktop" <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=$2
Comment=${5:-$2}
Exec=$3
Icon=$4
Terminal=${6:-false}
Categories=X-PhysicalAI;
EOF
}
L status        "Pipeline status"          "pai-ui status"        utilities-system-monitor "runs/, GPU instances, Batch jobs, this desktop's limits"
L runs          "Runs (read-only)"         "pai-ui runs"          folder-remote            "/mnt/runs — S3 Files view of s3://<artifacts-bucket>/runs/"
L nurec-view    "NuRec viewer (Isaac Sim)" "pai-ui nurec-view"    applications-graphics    "Open a nurec run's reconstruction in Isaac Sim"
L alpasim-drive "AlpaSim drive"            "pai-ui alpasim-drive" input-gaming             "Manual driving in AlpaSim (W/A/S/D, SPACE, ESC)"
L fiftyone      "FiftyOne app"             "pai-ui fiftyone"      applications-science     "FiftyOne on localhost:5151 (installed on first use)"
L fiftyone-review "FiftyOne review"        "pai-ui fiftyone-review" applications-science   "FiftyOne with the review plugin: search, tag filter, auto-labels (pai-fiftyone)"
L fiftyone-load "FiftyOne: load auto-labels" "pai-ui fiftyone-load" view-refresh        "An autolabel run -> 3D cuboids on the point cloud + 2D boxes on the cameras"
L fiftyone-videos "FiftyOne: overlay videos" "pai-ui fiftyone-videos" video-x-generic   "An annotation run's videos -> FiftyOne"
L fiftyone-search "FiftyOne: search result" "pai-ui fiftyone-search" system-search      "A search query result + its clips -> FiftyOne (read only)"
L cds           "Cosmos Dataset Search"    "pai-ui cds"           system-search            "CDS on localhost:8890 (installed on first use; pai-cds)"
L cvat          "CVAT (labelling)"         "pai-ui cvat"          applications-graphics    "CVAT on localhost:8080 (installed on first use; pai-cvat)"
L rerun         "rerun viewer"             "pai-ui rerun"         applications-science     "rerun-sdk viewer (installed on first use)"
L lichtblick    "Lichtblick (MCAP)"        "pai-ui lichtblick"    applications-science     "MCAP / ROS bag viewer (installed on first use)"
L ncore         "NCore viewer (ncore_vis)" "pai-ui ncore"         applications-science     "viser viewer for NCore v4 clips on localhost:8888"
L terminal      "Terminal at the repo"     "pai-ui repo-terminal" utilities-terminal       "$REPO"
L vscode        "VS Code (repo)"           "code $REPO"           code                     "$REPO"
L extend        "Extend desktop"           "pai-ui extend"        appointment-new          "Move the hard limit (DESKTOP_HOURS) later"
L password      "Copy sudo password"       "pai-password"         dialog-password          "Copy this launch's ubuntu password (sudo, polkit and app prompts) to the clipboard"
L readme        "Desktop README"           "xdg-open $UH/Desktop-README.txt" help-about
L run           "Pipeline command …"       "pai-run"              system-run               "Pick a pipeline command: the plan first, then Start in a dialog"
L dashboard     "CloudWatch dashboard"     "pai-ui dashboard"     utilities-system-monitor "PhysicalAiAutoOps dashboard in the browser (sign in to the console)"
L sfn           "Step Functions runs"      "pai-ui sfn"           view-list-details        "Recent PhysicalAiAutoOrchestration executions (pai-sfn)"
L usdz          "USDZ inspector"           "pai-ui usdz"          applications-graphics    "OpenUSD info / tree / compliance of a .usdz (pai-usdz)"
L search        "Search clips"             "pai-run search query" system-search            "Text query over the clip index (search query; operator credentials)"
# pai-run --list runs code of the clone: run it as the desktop user, not root. The name goes into a file name and
# Exec=, so check its form.
MADE=()
mapfile -t CMDS < <(sudo -u "$U" -H env PAI_REPO="$REPO" /usr/local/bin/pai-run --list 2>/dev/null)
for row in "${CMDS[@]}"; do
  IFS=$'\t' read -r path help <<<"$row"
  [[ "$path" =~ ^[a-z][a-z0-9-]*( [a-z][a-z0-9-]*)*$ ]] || continue
  L "cmd-${path// /-}" "$path" "pai-run $path" system-run "${help//[[:cntrl:]]/}"
  MADE+=("cmd-${path// /-}")
done
[ "${#MADE[@]}" -gt 0 ] || echo "[launchers] WARNING: no pipeline commands (no CLI in $REPO/.venv?): pai-run says why"

install -d /usr/share/desktop-directories /etc/xdg/menus/applications-merged
cat > /usr/share/desktop-directories/physical-ai.directory <<'EOF'
[Desktop Entry]
Type=Directory
Name=Physical AI
Icon=applications-science
EOF
cat > /etc/xdg/menus/applications-merged/physical-ai.menu <<'EOF'
<!DOCTYPE Menu PUBLIC "-//freedesktop//DTD Menu 1.0//EN" "http://www.freedesktop.org/standards/menu-spec/menu-1.0.dtd">
<Menu>
  <Name>Applications</Name>
  <Menu>
    <Name>Physical AI</Name>
    <Directory>physical-ai.directory</Directory>
    <Include><Category>X-PhysicalAI</Category></Include>
  </Menu>
</Menu>
EOF

# Xfce 4.16 trusts an executable launcher.
install -d -o "$U" -g "$U" "$UH/Desktop"
rm -f "$UH"/Desktop/pai-*.desktop
for id in status runs nurec-view alpasim-drive fiftyone fiftyone-review terminal run dashboard sfn extend password readme search; do
  [ -f "$APPS/pai-$id.desktop" ] || continue
  install -m 0755 -o "$U" -g "$U" "$APPS/pai-$id.desktop" "$UH/Desktop/pai-$id.desktop"
done
# An AMI or a persistent disk can keep old "Make targets" icons: they call names that pai-run does not know.
PC="$UH/Desktop/Pipeline commands"
install -d -o "$U" -g "$U" "$PC"
rm -f "$PC"/pai-cmd-*.desktop "$UH/Desktop/Make targets"/pai-make-*.desktop
rmdir "$UH/Desktop/Make targets" 2>/dev/null
for id in "${MADE[@]}"; do
  install -m 0755 -o "$U" -g "$U" "$APPS/pai-$id.desktop" "$PC/pai-$id.desktop"
done
echo "[launchers] $(ls "$APPS"/pai-*.desktop | wc -l) launchers, $(ls "$UH"/Desktop/pai-*.desktop | wc -l) on the desktop," \
  "${#MADE[@]} in 'Pipeline commands'"
