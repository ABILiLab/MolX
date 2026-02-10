#!/bin/bash
#SBATCH -p saigencir002
#SBATCH -N 1
#SBATCH -n 32
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=200GB

#SBATCH --output=Report/P-%x.%j.out
#SBATCH --error=Report/P-%x.%j.error


ulimit -c unlimited
export CUDA_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

fairseq-train \
--user-dir ../../graphormer \
--user-data-dir ../pretrain_dataset \
--num-workers 2 \
--ddp-backend=legacy_ddp \
--dataset-name combined_pcqm4mv2_moltextnet_pocket \
--dataset-source pyg \
--task multiloss_graph_prediction_with_flag \
--criterion l1_loss_with_coord \
--arch graphormer_base \
--num-classes 1 \
--attention-dropout 0.1 --act-dropout 0.1 --dropout 0.0 \
--optimizer adam --adam-betas '(0.9, 0.999)' --adam-eps 1e-8 --clip-norm 5.0 --weight-decay 0.0 \
--lr-scheduler p_decay --power 1 --warmup-updates 60000 --total-num-update 1000000 \
--lr 2e-4 --end-learning-rate 1e-9 \
--batch-size 32 \
--update-freq 8 \
--data-buffer-size 20 \
--save-dir ./ckpts_multi \
--save-interval 1 \
--save-interval-updates 5000 \
--distributed-world-size 1 \
--log-interval 30 \
--log-file ./ckpts_multi/train.log \
--keep-best-checkpoints 1 \
--keep-last-epochs 1 \
--best-checkpoint-metric loss \

