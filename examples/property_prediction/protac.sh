#!/bin/bash
#SBATCH -p saigencir002
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=200GB

#SBATCH --output=Report1/P-%x.%j.out
#SBATCH --error=Report1/P-%x.%j.error


n_gpu=1
epoch=500
max_epoch=$((epoch + 1))
batch_size=16
tot_updates=$((2000*epoch/batch_size/n_gpu))
warmup_updates=$((tot_updates*16/100))

export PYTHONUNBUFFERED=1

fairseq-train \
--user-dir ../../molx \
--user-data-dir ../customized_dataset \
--num-workers 0 \
--ddp-backend=legacy_ddp \
--dataset-name protac_dataset \
--dataset-source pyg \
--max-nodes 200 \
--task protac_prediction_with_flag \
--criterion binary_logloss_protac \
--arch molx_protac_base \
--num-classes 2 \
--attention-dropout 0.1 --act-dropout 0.1 --dropout 0.0 \
--optimizer adam --adam-betas '(0.9, 0.999)' --adam-eps 1e-8 --clip-norm 5.0 --weight-decay 0.0 \
--lr-scheduler polynomial_decay --power 1 --warmup-updates $warmup_updates --total-num-update $tot_updates \
--lr 1e-4 --end-learning-rate 1e-5 \
--batch-size $batch_size \
--fp16 \
--data-buffer-size 20 \
--max-epoch $max_epoch \
--save-dir ./ckpts \
--save-interval 10 \
--pretrained-model-name pcqm4mv2_graphormer_base \
--seed 1 \
--flag-m 1 \
--flag-step-size 0.01 \
--flag-mag 0.001 \
--pre-layernorm \
--log-format json \
--log-interval 50 \
--log-file ./ckpts/train.log \
--validate-interval 1 \
--encoder-layers 12 \
--encoder-embed-dim 768 \
--encoder-ffn-embed-dim 768 \
--encoder-attention-heads 32 \
#--reset-optimizer --reset-dataloader --reset-meters
