#!/usr/bin/env bash
# What disk does this box have, and how fast is it without the page cache?
# Sequential write and read with dd (O_DIRECT) and, if it can be installed,
# fio at a few queue depths. Run from the directory the tier files go to.
#
#   bash scripts/disk_bench.sh /home/daytona/kvtier 4096   # dir, MiB
set -uo pipefail
DIR=${1:-/home/daytona/kvtier}
MB=${2:-4096}
mkdir -p "$DIR"
F="$DIR/ddtest.bin"

echo "--- where the files go"
df -hT "$DIR"
findmnt -T "$DIR" -o TARGET,SOURCE,FSTYPE 2>/dev/null || true
lsblk -o NAME,SIZE,TYPE,ROTA,MODEL 2>/dev/null | grep -v '^sr' || true
for d in /sys/block/vd* /sys/block/nvme* /sys/block/sd*; do
  [ -e "$d" ] || continue
  echo "$(basename $d): rotational=$(cat $d/queue/rotational) sched=$(cat $d/queue/scheduler) max_sectors_kb=$(cat $d/queue/max_sectors_kb) nr_requests=$(cat $d/queue/nr_requests)"
done
uname -r
free -g
echo "drop_caches writable: $( (sync; echo 1 > /proc/sys/vm/drop_caches) 2>/dev/null && echo yes || echo no)"

echo "--- dd write, O_DIRECT, 16M blocks"
dd if=/dev/zero of="$F" bs=16M count=$((MB / 16)) oflag=direct conv=fsync 2>&1 | tail -1
echo "--- dd write, buffered + fsync"
dd if=/dev/zero of="$F.b" bs=16M count=$((MB / 16)) conv=fsync 2>&1 | tail -1
rm -f "$F.b"
sync
for bs in 1M 16M 64M; do
  echo "--- dd read, O_DIRECT, bs=$bs"
  dd if="$F" of=/dev/null bs=$bs iflag=direct 2>&1 | tail -1
done
echo "--- dd read, buffered after fadvise(DONTNEED) (what the old script relied on)"
${PY:-python3} - "$F" <<'EOF' || echo "no python to call fadvise"
import os, sys
fd = os.open(sys.argv[1], os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
EOF
dd if="$F" of=/dev/null bs=16M 2>&1 | tail -1
echo "--- dd read, buffered again (page cache warm)"
dd if="$F" of=/dev/null bs=16M 2>&1 | tail -1

if ! command -v fio >/dev/null; then
  (apt-get install -y -qq fio >/dev/null 2>&1 || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq fio >/dev/null 2>&1)) || true
fi
if command -v fio >/dev/null; then
  for qd in 1 4 32; do
    echo "--- fio seq read O_DIRECT bs=1M iodepth=$qd"
    fio --name=r --filename="$F" --rw=read --bs=1M --direct=1 --ioengine=libaio --iodepth=$qd \
      --size=${MB}M --runtime=20 --time_based=0 --group_reporting 2>&1 | grep -E "READ:|^ +clat \(usec\)" | head -2
  done
  echo "--- fio seq read O_DIRECT bs=4M iodepth=8 numjobs=4"
  fio --name=r --filename="$F" --rw=read --bs=4M --direct=1 --ioengine=libaio --iodepth=8 --numjobs=4 \
    --size=$((MB / 4))M --offset_increment=$((MB / 4))M --group_reporting 2>&1 | grep -E "READ:" | head -1
  echo "--- fio seq write O_DIRECT bs=1M iodepth=32"
  fio --name=w --filename="$DIR/fio_w.bin" --rw=write --bs=1M --direct=1 --ioengine=libaio --iodepth=32 \
    --size=${MB}M --group_reporting 2>&1 | grep -E "WRITE:" | head -1
  rm -f "$DIR/fio_w.bin"
else
  echo "fio not available"
fi
rm -f "$F"
echo "--- disk bench done"
