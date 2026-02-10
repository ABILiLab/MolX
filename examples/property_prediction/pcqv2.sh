#!/bin/bash
#SBATCH -p saigencir002
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:4
#SBATCH --mem=200GB

#SBATCH --output=Report/P-%x.%j.out
#SBATCH --error=Report/P-%x.%j.error

ulimit -c unlimited
export CUDA_VISIBLE_DEVICES=0,1,2,3

fairseq-train \
--user-dir ../../graphormer \
--num-workers 2 \
--ddp-backend=legacy_ddp \
--dataset-name pcqm4mv2 \
--dataset-source ogb \
--task graph_prediction \
--criterion l1_loss \
--arch graphormer_base \
--num-classes 1 \
--attention-dropout 0.1 --act-dropout 0.1 --dropout 0.0 \
--optimizer adam --adam-betas '(0.9, 0.999)' --adam-eps 1e-8 --clip-norm 5.0 --weight-decay 0.0 \
--lr-scheduler polynomial_decay --power 1 --warmup-updates 60000 --total-num-update 1000000 \
--lr 2e-4 --end-learning-rate 1e-9 \
--batch-size 128 \
--fp16 \
--data-buffer-size 20 \
--save-dir ./ckpts \
--save-interval 20 \
--distributed-world-size 4
