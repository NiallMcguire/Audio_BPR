#!/bin/bash
#SBATCH --job-name=bpr-gen_subject_10fold_transformer_typing_continuous_fold06_seed42-retry80g
#SBATCH --partition=gpu
#SBATCH --time=1-00:00:00
#SBATCH --mem=256G
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu01,gpu02,gpu04,gpu05
#SBATCH --output=/users/gxb18167/Authentic_Query_BPR/Audio_BPR/prepared_experiments_20261203_transformer_typing_oom_retries/logs/gen_subject_10fold_transformer_typing_continuous_fold06_seed42-%j.out
#SBATCH --error=/users/gxb18167/Authentic_Query_BPR/Audio_BPR/prepared_experiments_20261203_transformer_typing_oom_retries/logs/gen_subject_10fold_transformer_typing_continuous_fold06_seed42-%j.err
set -euo pipefail
cd /users/gxb18167/Authentic_Query_BPR/Audio_BPR
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
/users/gxb18167/envs/bpr_fm/bin/python /users/gxb18167/Authentic_Query_BPR/Audio_BPR/controller.py --data_paths /users/gxb18167/Authentic_Query_BPR/dataset/authentic_typing_pairs/authentic_typing_continuous_query_response_pairs.npy /users/gxb18167/Authentic_Query_BPR/dataset/authentic_typing_pairs/authentic_typing_continuous_question_ict_pairs.npy /users/gxb18167/BPR_mean_pooling_inputs/alice_ict_pairs_RUNTIME_MASKING.npy /users/gxb18167/BPR_mean_pooling_inputs/nieuwland_all_labs_ict_pairs_RUNTIME_MASKING.npy --pooling_strategy mean --encoder_type dual --query_type eeg --batch_size 32 --lr 3e-05 --epochs 200 --patience 20 --seed 42 --training_masking_level 90 --enable_multi_masking_validation --validation_masking_levels 0 25 50 75 90 100 --primary_masking_level 90 --output_dir /users/gxb18167/Authentic_Query_BPR/Audio_BPR/prepared_experiments_20261203_transformer_typing_oom_retries/results/gen_subject_10fold_transformer_typing_continuous_fold06_seed42 --experiment-name gen_subject_10fold_transformer_typing_continuous_fold06_seed42 --ablation-sources typing_continuous_query_response typing_continuous_question_ict audio visual --wandb-project 'Authentic Queries BPR' --wandb-run-name aqbpr_gen_subject_10fold_transformer_typing_continuous_fold06_seed42_mean_seed42_retry80g_subject_10foldsplit --split-strategy subject_10fold --split-seed 42 --grad-clip 5.0 --min-epochs 10 --max_eeg_len 100 --primary-eval-source authentic_typing --balance_sources --best-checkpoint-copy --eeg_arch transformer --multi-positive-loss --use_pretrained_text --no_lora --cv-fold 6
