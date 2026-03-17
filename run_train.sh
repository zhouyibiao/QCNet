DATASET_ROOT="/data/yibiao.zhou/datasets/Argoverse_2_Motion_Forecasting_Dataset/"
BATCH_SIZE=8
DEVICES=8
LOG_DIR="logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_$(date +%Y%m%d_%H%M%S).log"
echo "Logging to $LOG_FILE"
python train_qcnet.py \
    --accelerator musa \
    --root "$DATASET_ROOT" \
    --train_batch_size $BATCH_SIZE \
    --val_batch_size $BATCH_SIZE \
    --test_batch_size $BATCH_SIZE \
    --devices $DEVICES \
    --dataset argoverse_v2 \
    --num_historical_steps 50 \
    --num_future_steps 60 \
    --num_recurrent_steps 3 \
    --pl2pl_radius 150 \
    --time_span 10 \
    --pl2a_radius 50 \
    --a2a_radius 50 \
    --num_t2m_steps 30 \
    --pl2m_radius 150 \
    --a2m_radius 150 \
    --max_steps 100 \
    --max_epochs -1 \
    --throughput_log_steps 20 \
#>> "$LOG_FILE" 2>&1
