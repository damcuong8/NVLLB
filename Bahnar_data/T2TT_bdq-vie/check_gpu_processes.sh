#!/bin/bash
echo "=== Processes đang dùng GPU ==="
nvidia-smi --query-compute-apps=pid,process_name,gpu_uuid --format=csv,noheader | \
  awk -F', ' '{print $1 " | " $2 " | GPU: " substr($3, 1, 8)}' | \
  sort -t'|' -k3

echo ""
echo "=== Chi tiết từng process ==="
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
  echo "--- PID $pid ---"
  ps -fp $pid 2>/dev/null | tail -1
  echo "Command: $(ps -p $pid -o args= 2>/dev/null | cut -c1-100)"
  echo ""
done
