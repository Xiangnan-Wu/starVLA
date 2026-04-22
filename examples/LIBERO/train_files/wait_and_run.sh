#!/bin/bash
# ============================================================================
# GPU 空闲自动启动训练脚本
#
# 用法:
#   bash wait_and_run.sh <训练脚本路径>
#   bash wait_and_run.sh run_libero_idm_train.sh
#
# 可选环境变量:
#   CHECK_INTERVAL   - 检查间隔秒数 (默认 60)
#   REQUIRED_GPUS    - 需要空闲的 GPU 数量 (默认 8)
#   MEM_THRESHOLD    - GPU 显存占用低于此值(MiB)视为空闲 (默认 500)
# ============================================================================

TRAIN_SCRIPT="${1:?请提供训练脚本路径，例如: bash wait_and_run.sh run_libero_idm_train.sh}"
CHECK_INTERVAL="${CHECK_INTERVAL:-60}"
REQUIRED_GPUS="${REQUIRED_GPUS:-8}"
MEM_THRESHOLD="${MEM_THRESHOLD:-500}"

PROJECT_ROOT="/DATA/disk1/wxn/starVLA"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

check_gpus_free() {
    local free_count=0
    local total_gpus
    total_gpus=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)

    while IFS=, read -r idx mem_used gpu_util; do
        mem_used=$(echo "$mem_used" | tr -d ' MiB')
        gpu_util=$(echo "$gpu_util" | tr -d ' %')

        if (( $(echo "$mem_used < $MEM_THRESHOLD" | bc -l) )) && (( gpu_util < 5 )); then
            ((free_count++))
        fi
    done < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)

    log "GPU 状态: ${free_count}/${total_gpus} 空闲 (需要 ${REQUIRED_GPUS} 张)"
    (( free_count >= REQUIRED_GPUS ))
}

# --- 主循环 ---
log "=========================================="
log "GPU 监控启动"
log "训练脚本: ${TRAIN_SCRIPT}"
log "检查间隔: ${CHECK_INTERVAL}s"
log "需要空闲 GPU: ${REQUIRED_GPUS} 张"
log "显存阈值: <${MEM_THRESHOLD} MiB 视为空闲"
log "=========================================="

while true; do
    if check_gpus_free; then
        log "✓ GPU 空闲，启动训练!"
        cd "$PROJECT_ROOT" || exit 1
        bash "$TRAIN_SCRIPT"
        exit_code=$?
        log "训练结束，退出码: ${exit_code}"
        exit $exit_code
    fi
    sleep "$CHECK_INTERVAL"
done
