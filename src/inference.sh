# torchrun --nproc_per_node 1 -m main \
#     --model ViT-B-16-DINO \
#     --resume /data0/liurongqiang/Code/flair-main/src/logs/2025_09_24-21_40_53-model_ViT-B-16-DINO-lr_0.0001-b_192-j_12-p_amp/checkpoints/epoch_26.pt \
#     --inference-with-flair \
#     --dci-retrieval-dir    /data0/liurongqiang/Code/flair-main/datasets/dci   \
#     --retrieval-dci \
#     --batch-size 128 \
#     --precision amp \
#     --workers 25 \






torchrun --nproc_per_node 1 -m main \
    --model ViT-B-16-DINO \
    --resume /home/liu_rongqiang/myCode/flair-main/src/logs_cc3m_new/2025_11_16-18_45_52-model_ViT-B-16-DINO-lr_0.0001-b_168-j_24-p_amp/checkpoints/epoch_25.pt \
    --inference-with-flair \
    --coco-data-root-dir                /home/liu_rongqiang/myCode/flair-main/datasets/coco \
    --flickr-data-root-dir              /home/liu_rongqiang/myCode/flair-main/datasets/flickr30k-images \
    --iiw-retrieval-dir                 /home/liu_rongqiang/myCode/flair-main/datasets/imageinwords/ \
    --docci-retrieval-dir               /home/liu_rongqiang/myCode/flair-main/datasets/docci \
    --dci-retrieval-dir                 /home/liu_rongqiang/myCode/flair-main/datasets/dci   \
    --urban-1k-retrieval-dir            /home/liu_rongqiang/myCode/flair-main/datasets/Urban1k \
    --sharegpt4v-retrieval-dir          /home/liu_rongqiang/myCode/flair-main/datasets/share4v    \
    --retrieval-coco \
    --retrieval-flickr \
    --batch-size 128 \
    --precision amp \
    --workers 25 \
    --retrieval-dci \
    --retrieval-sharegpt4v-10k    \
    --retrieval-urban-1k \
    --retrieval-sharegpt4v-1k \
    --retrieval-docci \
    --retrieval-iiw \

    
    


    



