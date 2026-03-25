#!/bin/bash
echo "=== Kiểm tra training processes ==="
echo ""
echo "1. Processes từ s2t environment đang dùng GPU:"
nvidia-smi --query-compute-apps=pid,process_name,gpu_uuid --format=csv,noheader | grep s2t

echo ""
echo "2. Tất cả Python processes đang dùng GPU (grouped by GPU):"
nvidia-smi --query-compute-apps=pid,process_name,gpu_uuid --format=csv,noheader | \
  awk -F', ' '{gsub(/GPU-/, "", $3); gsub(/[a-f0-9-]+/, "", $3); print "PID " $1 " | " $2 " | GPU: " $3}' | \
  sort -t'|' -k3

echo ""
echo "3. Số lượng processes per GPU:"
nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | \
  awk -F', ' '{print $2}' | sort | uniq -c | \
  awk '{print "GPU " substr($2, 5, 1) ": " $1 " processes"}'

echo ""
echo "Lưu ý: Với distributed training 2 GPU, bạn chỉ nên thấy:"
echo "  - GPU 0: 1 process (rank 0)"
echo "  - GPU 1: 1 process (rank 1)"
