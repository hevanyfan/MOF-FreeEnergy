#!/bin/bash --login
#SBATCH --job-name=eval-mof-fe-se
#SBATCH -p gpuA
#SBATCH -G 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-gpu=125G
#SBATCH --time=12:00:00
#SBATCH --output=/net/scratch/t41197yh/evaluating-result/%x-%j.out
#SBATCH --error=/net/scratch/t41197yh/evaluating-result/%x-%j.err
#SBATCH --export=ALL

set -euo pipefail

# -----------------------------
# 1) Activate environment
# -----------------------------
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
else
  source /mnt/iusers01/fse-ugpgt01/ceas01/t41197yh/miniconda3/etc/profile.d/conda.sh
fi
conda activate mof_fe310

# -----------------------------
# 2) Project paths
# -----------------------------
export PYTHONNOUSERSITE=1
export PROJ="/net/scratch/t41197yh/MOF-FreeEnergy"
cd "$PROJ"
ENV_PY="$(which python)"
# PYTHONPATH 可能在当前 shell 中尚未定义；使用 ${VAR:+...} 模式可以在 set -u 打开时避免
# "unbound variable" 错误，同时把项目的 src 目录追加到已有的 PYTHONPATH。
export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"

: "${SLURM_CPUS_PER_TASK:=4}"
: "${SLURM_GPUS_PER_TASK:=1}"

INFER_BS=512

# FE_atom checkpoint + data
FE_CKPT="$PROJ/checkpoints/fe_atom/best_llmprop_finetune-mofseq_checkpoint_for_MOF_FE_atom_prediction_regression_no_stopwords_and_lengths_and_angles_replaced_512_tokens_12_epochs_0.001_0.5_training_size_100%.pt"
FE_TRAIN="$PROJ/data/fe_atom/mofseq/train.csv"
FE_TEST="$PROJ/data/fe_atom/mofseq/test.csv"

# SE_atom checkpoint + data
SE_CKPT="$PROJ/checkpoints/se_atom/best_llmprop-mofseq_checkpoint_for_MOF_SE_atom_prediction_regression_no_stopwords_and_lengths_and_angles_replaced_768_tokens_6_epochs_0.001_0.5_training_size_100%.pt"
SE_TRAIN="$PROJ/data/se_atom/mofseq/train.csv"
SE_TEST="$PROJ/data/se_atom/mofseq/test.csv"

# -----------------------------
# 3) Sanity checks
# -----------------------------
check_path() {
  local label="$1"
  local path="$2"
  if [[ ! -f "$path" && ! -d "$path" ]]; then
    echo "[ERROR] Missing ${label}: ${path}" >&2
    exit 1
  fi
}

check_path "FE checkpoint" "$FE_CKPT"
check_path "SE checkpoint" "$SE_CKPT"
check_path "FE train split" "$FE_TRAIN"
check_path "FE test split" "$FE_TEST"
check_path "SE train split" "$SE_TRAIN"
check_path "SE test split" "$SE_TEST"

# -----------------------------
# 4) GPU visibility
# -----------------------------
srun -G "$SLURM_GPUS_PER_TASK" nvidia-smi || true

# -----------------------------
# 5) Evaluation helper
# -----------------------------
run_eval() {
  local job_label="$1"
  local checkpoint="$2"
  local property="$3"
  local max_len="$4"
  local model_name="$5"
  local train_csv="$6"
  local test_csv="$7"

  echo "=== Evaluating ${job_label} (${property}) ==="
  srun -G "$SLURM_GPUS_PER_TASK" -c "$SLURM_CPUS_PER_TASK" "$ENV_PY" -u src/llmprop_evaluate.py \
    --checkpoint "$checkpoint" \
    --property_name "$property" \
    --input_type mofseq \
    --max_len "$max_len" \
    --inference_bs "$INFER_BS" \
    # Dropout 在 eval() 模式下本就不会生效，而旧版本 evaluate 脚本也不接受 --drop_rate；
    # 因此这里不再显式传参，以兼容两种实现。
    --pooling cls \
    --model_name "$model_name" \
    --normalizer z_norm \
    --train_data_path "$train_csv" \
    --test_data_path "$test_csv"
  echo "=== Completed ${job_label} (${property}) ==="
}

# -----------------------------
# 6) Run evaluations
# -----------------------------
run_eval "FE-atom checkpoint" "$FE_CKPT" "FE_atom" 512 "llmprop_finetune" "$FE_TRAIN" "$FE_TEST"
run_eval "SE-atom checkpoint" "$SE_CKPT" "SE_atom" 768 "llmprop" "$SE_TRAIN" "$SE_TEST"

echo "All evaluations finished."
