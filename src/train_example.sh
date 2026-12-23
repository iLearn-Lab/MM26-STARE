torchrun --nnode 1 --nproc_per_node 4 -m main \
    --model ViT-B-16-FLAIR \
    --use-flair-loss \
    --add-mps-loss \
    --train-dataset-type webdataset  \
    --lr 5e-4 \
    --warmup 2000 \
    --epochs 32  \
    --caption-sampling-mode diverse_sampling \
    --num-sampled-captions 8 \
    --log-every-n-steps 100 \
    --train-data '/home/liu_rongqiang/myCode/Long-CLIP/flair-main/datasets/scraped_cc3m/{00000..00574}.tar' \
    --train-num-samples  2823019 \
    --batch-size 320 \
    --precision amp \
    --workers 48 \
    --delete-previous-checkpoint \
    --beta1 0.9 \
    --beta2 0.98 \
    --wd 0.5 \
    --eps 1e-8 \
    


    



