#!/bin/bash
# Pod boot: clone the tuning branch, install, then run each tuning/jobs/*.sh once (pulling every 30 s).
# Results go to /workspace/out/<job>.txt, served on :8000.
mkdir -p /workspace/out && cd /workspace
(cd /workspace/out && nohup python -m http.server 8000 >/dev/null 2>&1 &)
exec > /workspace/out/boot.txt 2>&1
set -x
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv
git clone -q -b claude/project-thread-6d88w9 https://github.com/amirlivneh/liger-kernel.git lk
cd lk
pip install -q -U ${TORCH_PIN:-torch} 2>&1 | tail -2
pip install -q -e . 2>&1 | tail -2
pip install -q pytest transformers 2>&1 | tail -2
python -c "import torch,triton;print('STACK torch',torch.__version__,'triton',triton.__version__,torch.cuda.get_device_name())"
echo BOOT_DONE
set +x
while true; do
  git pull -q --ff-only 2>/dev/null || { git fetch -q origin && git reset -q --hard origin/claude/project-thread-6d88w9; }
  for j in tuning/jobs/*.sh; do
    n=$(basename "$j" .sh)
    [ -e "/workspace/out/$n.txt" ] && continue
    echo "RUNNING $(date)" > "/workspace/out/$n.txt"
    bash "$j" >> "/workspace/out/$n.txt" 2>&1
    echo "JOB_DONE rc=$? $(date)" >> "/workspace/out/$n.txt"
  done
  sleep 30
done
