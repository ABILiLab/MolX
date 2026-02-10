#!/bin/bash
#SBATCH -p saigencir002
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=200GB

#SBATCH --output=../ADC_dataset/Report/P-%x.%j.out
#SBATCH --error=../ADC_dataset/Report/P-%x.%j.error
#SBATCH --mail-type=ALL
#SBATCH --mail-user=a1234809@adelaide.edu.au

n_gpu=1
epoch=50
max_epoch=$((epoch + 1))
batch_size=4
tot_updates=$((2000*epoch/batch_size/n_gpu))
warmup_updates=$((tot_updates*16/100))

export PYTHONUNBUFFERED=1

fairseq-train \
--user-dir ../../graphormer \
--user-data-dir ../ADC_dataset \
--num-workers 0 \
--ddp-backend=legacy_ddp \
--dataset-name adc_dataset \
--dataset-source pyg \
--max-nodes 500 \
--task ADC_prediction_with_flag \
--criterion binary_logloss_adc \
--arch molx_adc_base \
--num-classes 1 \
--attention-dropout 0.1 --act-dropout 0.1 --dropout 0.1 \
--optimizer adam --adam-betas '(0.9, 0.999)' --adam-eps 1e-8 --clip-norm 5.0 --weight-decay 0.0 \
--lr-scheduler polynomial_decay --power 1 --warmup-updates $warmup_updates --total-num-update $tot_updates \
--lr 2e-4 --end-learning-rate 1e-6 \
--batch-size $batch_size \
--fp16 \
--data-buffer-size 20 \
--max-epoch $max_epoch \
--save-dir ./ckpts_adc \
--save-interval 20 \
--pretrained-model-name multi_graphormer_base \
--seed 1 \
--flag-m 1 \
--flag-step-size 0.01 \
--flag-mag 0.001 \
--pre-layernorm \
--log-format json \
--log-interval 50 \
--log-file ./ckpts_adc/train.log \
--validate-interval 1 \
--encoder-layers 12 \
--encoder-embed-dim 768 \
--encoder-ffn-embed-dim 768 \
--encoder-attention-heads 32 \
#--reset-optimizer --reset-dataloader --reset-meters
