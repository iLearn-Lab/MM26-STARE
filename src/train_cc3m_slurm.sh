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
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1 
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# export NCCL_ASYNC_ERROR_HANDLING=1
export MASTER_PORT=12802

# master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
# export MASTER_ADDR=$master_addr

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 MASTER_ADDR=127.0.0.1 MASTER_PORT=12803 \
torchrun --standalone --nproc_per_node=8 -m main \
  --logs-dir ./logs_cc3m_new \
  --model ViT-B-16-DINO \
  --use-flair-loss --add-mps-loss \
  --train-dataset-type webdataset \
  --lr 1e-4 --warmup 2000 --epochs 32 \
  --caption-sampling-mode diverse_sampling --num-sampled-captions 8 \
  --log-every-n-steps 100 \
  --train-data '/home/liu_rongqiang/myCode/flair-main/datasets/scraped_cc3m/{00000..00574}.tar' \
  --train-num-samples 2823019 \
  --precision amp \
  --workers 24 \
  --beta1 0.9 --beta2 0.98 --wd 0.5 --eps 1e-8 --dist-backend nccl \
  --max-merged-num 3 --batch-size 76 \
  --urban-1k-retrieval-dir  /home/liu_rongqiang/myCode/flair-main/datasets/Urban1k \
  --inference-with-flair \
  --retrieval-urban-1k \
  --resume /home/liu_rongqiang/myCode/flair-main/src/logs_cc3m_new/2025_11_20-09_29_30-model_ViT-B-16-DINO-lr_0.0001-b_136-j_24-p_amp/checkpoints/epoch_19.pt \
    



  
# --delete-previous-checkpoint \

#134 \
# srun env -u CUDA_VISIBLE_DEVICES python -u -m torchrun \
#     --nnode=$SLURM_JOB_NUM_NODES --nproc_per_node=gpu --rdzv_id=$SLURM_JOB_ID \
#     --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT --rdzv_backend=c10d -m main \
#     --logs-dir ./logs \
#     --model ViT-B-16-FLAIR \
#     --use-flair-loss \
#     --add-mps-loss \
#     --train-dataset-type webdataset  \
#     --lr 5e-4 \
#     --warmup 2000 \
#     --epochs 32  \
#     --caption-sampling-mode diverse_sampling \
#     --num-sampled-captions 8 \
#     --log-every-n-steps 100 \
#     --train-data '/home/liu_rongqiang/myCode/Long-CLIP/flair-main/datasets/scraped_cc3m/{00000..00574}.tar' \
#     --train-num-samples 2823019 \
#     --delete-previous-checkpoint \
#     --batch-size 128 \
#     --precision amp \
#     --workers 48 \
#     --beta1 0.9 \
#     --beta2 0.98 \
#     --wd 0.5 \
#     --eps 1e-8 \

