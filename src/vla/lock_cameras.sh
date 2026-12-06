#!/usr/bin/env bash
# Lock exposure / gain / white balance on the cell cameras (values measured 2026-12-05 to match
# the auto picture under the room's fluorescent light). V4L2 settings are lost on replug/reboot:
# re-run this then. Run it while no Studio session holds the cameras.
#   src/vla/lock_cameras.sh          apply      src/vla/lock_cameras.sh --auto   back to auto
# Exposure units are 100 us; 200 = 20 ms = two 50 Hz mains cycles (no flicker).
set -u

color_node() {  # $1 = by-id prefix -> the node that streams YUYV/MJPG colour (not depth/IR)
  for l in /dev/v4l/by-id/$1*; do
    d=$(readlink -f "$l")
    if v4l2-ctl -d "$d" --list-formats 2>/dev/null | grep -qE "'(YUYV|MJPG)'" &&
       ! v4l2-ctl -d "$d" --list-formats 2>/dev/null | grep -qE "'(Z16 |GREY)'"; then echo "$d"; return; fi
  done
}

set_ctl() { for kv in "${@:2}"; do v4l2-ctl -d "$1" -c "$kv" || echo "  FAILED $kv on $1"; done; }  # one at a time: order matters

OVERHEAD=$(color_node usb-Intel_R__RealSense_TM__Depth_Camera_415_Intel_R__RealSense_TM__Depth_Camera_415_344223022170)   # D415 243622063627
INSPECT=$(color_node usb-Intel_R__RealSense_TM__Depth_Camera_415_Intel_R__RealSense_TM__Depth_Camera_415_344223022992)    # D415 243722061698
WRIST=$(color_node usb-Sonix_Technology_Co.__Ltd._USB2.0_CAM1_USB2.0_CAM1)

for n in OVERHEAD INSPECT WRIST; do [ -n "${!n}" ] || echo "WARNING: $n camera not found"; done
# SKIP_INSPECT=1: leave the side (inspection) D415 alone. sort_cycle sets it itself (the PatchCore photo lock) and
# runs this script afterwards at the start pose, so it must not overwrite that.
[ -n "${SKIP_INSPECT:-}" ] && INSPECT="" && echo "side (inspection) camera skipped (SKIP_INSPECT)"

if [ "${1:-}" = "--auto" ]; then
  for d in $OVERHEAD $INSPECT $WRIST; do set_ctl "$d" auto_exposure=3 white_balance_automatic=1; done
  echo "cameras back on auto"; exit 0
fi

# D415s: auto off first (gain is refused while auto exposure is on)
[ -n "$OVERHEAD" ] && set_ctl "$OVERHEAD" auto_exposure=1 white_balance_automatic=0 power_line_frequency=1 \
  exposure_time_absolute=200 gain=8 white_balance_temperature=3800
[ -n "$INSPECT" ] && set_ctl "$INSPECT" auto_exposure=1 white_balance_automatic=0 power_line_frequency=1 \
  exposure_time_absolute=200 gain=16 white_balance_temperature=4000
# Wrist (Sonix): exposure locked; WB stays AUTO - its manual WB gives a strong green cast at every temperature.
[ -n "$WRIST" ] && set_ctl "$WRIST" exposure_dynamic_framerate=0 auto_exposure=1 power_line_frequency=1 \
  exposure_time_absolute=100 gain=0 white_balance_automatic=1

for n in OVERHEAD INSPECT WRIST; do
  [ -n "${!n}" ] && echo "$n ${!n}: $(v4l2-ctl -d ${!n} -C auto_exposure,exposure_time_absolute,gain,white_balance_automatic,white_balance_temperature 2>/dev/null | tr '\n' ' ')"
done
