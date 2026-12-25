#!/bin/bash -x
#SBATCH --nodes=2
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=48
#SBATCH --job-name=train_cc3m_slurm
#SBATCH --account=ACCOUNT_NAME
#SBATCH --partition PARTITION_NAME

# source flair_env/bin/activate
# cd flair/src
# export NCCL_SOCKET_IFNAME=eno2
# export GLOO_SOCKET_IFNAME=eno2

export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800      # 例如调大到30分钟
export TORCH_NCCL_ENABLE_MONITORING=0
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1 
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_ASYNC_ERROR_HANDLING=1
export MASTER_PORT=12802

# master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
# export MASTER_ADDR=$master_addr

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 MASTER_ADDR=127.0.0.1 MASTER_PORT=12803 \
torchrun --standalone --nproc_per_node=8 -m main \
    --logs-dir ./logs_cc12m \
    --model ViT-B-16-DINO \
    --use-flair-loss \
    --add-mps-loss \
    --train-dataset-type webdataset  \
    --lr 1e-4 \
    --warmup 2000 \
    --epochs 32  \
    --caption-sampling-mode diverse_sampling \
    --num-sampled-captions 8 \
    --log-every-n-steps 100 \
    --train-data                     \
    --precision amp \
    --workers 48 \
    --beta1 0.9 --beta2 0.98 --wd 0.5 --eps 1e-8 \
    --max-merged-num 3 --batch-size 136 \
    --urban-1k-retrieval-dir         \
    --coco-data-root-dir             \
    --flickr-data-root-dir           \
    --iiw-retrieval-dir              \
    --docci-retrieval-dir            \
    --dci-retrieval-dir              \
    --sharegpt4v-retrieval-dir       \
    --inference-with-flair \
    --retrieval-urban-1k \
    --retrieval-flickr \
    --train-num-samples 10010225 
