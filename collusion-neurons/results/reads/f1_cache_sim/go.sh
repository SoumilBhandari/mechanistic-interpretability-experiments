cd /work/hdd/bkfk/sbhandari6/dryrun/kvsim; export LD_LIBRARY_PATH=/sw/rh9.4/user/python/conda-env/pytorch-2.8-cu128/lib:$LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=1
P=/work/nvme/bkfk/sbhandari6/venvs/venv_vllm_7be274e79cb31158/bin/python
for a in "$@"; do nice -n 15 timeout ${T:-100} $P -B sim.py $a 2>&1 | grep -v -i "warn" | tail -n 2 & done; wait
