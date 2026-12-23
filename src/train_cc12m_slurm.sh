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

CUDA_VISIBLE_DEVICES=0,1,2 MASTER_ADDR=127.0.0.1 MASTER_PORT=12803 \
torchrun --standalone --nproc_per_node=3 -m main \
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
    --train-data                    '/home/liu_rongqiang/myCode/flair-main/datasets/scraped_cc3m/{00000..00574}.tar::/home/liu_rongqiang/myCode/flair-main/datasets/scraped_cc12m/{00000..02043}.tar' \
    --precision amp \
    --workers 48 \
    --beta1 0.9 --beta2 0.98 --wd 0.5 --eps 1e-8 \
    --max-merged-num 3 --batch-size 136 \
    --urban-1k-retrieval-dir        /home/liu_rongqiang/myCode/flair-main/datasets/Urban1k \
    --coco-data-root-dir            /home/liu_rongqiang/myCode/flair-main/datasets/coco \
    --flickr-data-root-dir          /home/liu_rongqiang/myCode/flair-main/datasets/flickr30k-images \
    --iiw-retrieval-dir             /home/liu_rongqiang/myCode/flair-main/datasets/imageinwords/ \
    --docci-retrieval-dir           /home/liu_rongqiang/myCode/flair-main/datasets/docci \
    --dci-retrieval-dir             /home/liu_rongqiang/myCode/flair-main/datasets/dci   \
    --sharegpt4v-retrieval-dir      /home/liu_rongqiang/myCode/flair-main/datasets/share4v    \
    --inference-with-flair \
    --retrieval-urban-1k \
    --retrieval-flickr \
    --train-num-samples 10010225 \
    --resume /home/liu_rongqiang/myCode/flair-main/src/logs_cc12m/2026_03_11-21_52_14-model_ViT-B-16-DINO-lr_0.0001-b_136-j_48-p_amp/checkpoints/epoch_7.pt
    # --retrieval-coco \
    # --retrieval-flickr \
    # --retrieval-docci \
    # --retrieval-iiw \
    # --retrieval-dci \
    # --retrieval-sharegpt4v-1k \
    # --retrieval-sharegpt4v-10k    \
    # --resume /home/liu_rongqiang/myCode/flair-main/src/logs_cc12m/2025_10_11-10_20_06-model_ViT-B-16-DINO-lr_0.0005-b_360-j_48-p_amp/checkpoints/epoch_25.pt    \
    # --train-data                    '/home/liu_rongqiang/myCode/flair-main/datasets/scraped_cc12m/{00000..02043}.tar::/home/liu_rongqiang/myCode/flair-main/datasets//scraped_cc3m/{00000..00574}.tar' \
    


