#!/bin/bash
# @image harbor.sourcefind.cn:5443/hcu/admin/base/sglang@sha256:a19a5f25ef700c8fc8f830402eb23dd698a21fc3de49b3652c78391ad177bdd7
# @farm Qwen3.8-27B-37561816e66b Qwen3.8-27B-37561816e66b-1M
# @name q38-sglang0518-bw100
# @port 8120
# @gpus 0,1,2,3
# @expect-gpu 4
# @requires $MODELS_ROOT/Qwen3.8-27B-37561816e66b $CFGDIR/runtime_check.py $CFGDIR/gfx928_compat.py $CFGDIR/model-manifest.json
# @attest 发行版本自证:Q38_RUNTIME_VERSION=
# @attest HCU四卡自证:Q38_HCU_PLATFORM=
# @attest 文本后端请求（非执行证明）:Q38_LINE20_ATTENTION_REQUEST=
# @attest 多模态FA3配置:mm_attention_backend='fa3'
# @attest GDN调度器构建:GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel
# @attest NEXTN规范化算法:speculative_algorithm='EAGLE'
# @attest NEXTN专用MTP:type=Qwen3_5ForCausalLMMTP
# 厂商将NEXTN规范化为EAGLE；还必须有专用MTP加载证据，不能只认CLI请求值。
set -euo pipefail

CFGDIR="${CFGDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
WORK="${WORK:-$(dirname "$CFGDIR")}"
MODELS_ROOT="${MODELS_ROOT:-/data/models}"
BASE="$MODELS_ROOT/Qwen3.8-27B-37561816e66b"
M="$MODELS_ROOT/Qwen3.8-27B-37561816e66b-1M"
NAME="${NAME:-q38-sglang0518-bw100}"
GPUS="${GPUS:-0,1,2,3}"
PORT="${PORT:-8120}"
HOST="${HOST:-127.0.0.1}"
CTX="${CTX:-1000000}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-1000000}"
MEM_FRAC="${MEM_FRAC:-0.80}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-8}"
MODEL_CHECK_TIMEOUT="${MODEL_CHECK_TIMEOUT:-1800}"
SHM_SIZE="${SHM_SIZE:-32g}"
IMAGE="harbor.sourcefind.cn:5443/hcu/admin/base/sglang@sha256:a19a5f25ef700c8fc8f830402eb23dd698a21fc3de49b3652c78391ad177bdd7"

if [[ ! "$GPUS" =~ ^[0-9]+,[0-9]+,[0-9]+,[0-9]+$ ]] ||
   [ "$(tr ',' '\n' <<<"$GPUS" | sort -nu | wc -l)" -ne 4 ]; then
  echo "✗ 20线仅支持四张不同GPU的列表，例如 GPUS=0,1,2,3" >&2
  exit 1
fi
: "${LAUNCH_ID:?请通过打包后的 up.sh start 启动20线}"
PKGV="$(awk '{print $2}' "$WORK/VERSION")"
[ -n "$PKGV" ] || { echo "✗ 缺少拉起包版本身份" >&2; exit 1; }
# S2只负责已有资产和农场准备；固定制品在创建容器前逐文件完整校验。
timeout "$MODEL_CHECK_TIMEOUT" python3 "$CFGDIR/runtime_check.py" verify "$BASE" "$M"
if timeout 15 docker info >/dev/null 2>&1; then DOCKER=(docker); else DOCKER=(sudo -n docker); fi
CACHE="$WORK/cache-$NAME"
mkdir -p "$CACHE/triton" "$CACHE/inductor" "$CACHE/hf"

# host网络下默认仅监听宿主loopback；不在本线开放公网或改防火墙。
# 模型根的同路径只读挂载保证绝对软链可解析，农场仍固定挂到模型入口。
timeout 60 "${DOCKER[@]}" run -d --pull=never --restart=no --name "$NAME" \
  --label line=20 --label publisher=01ma --label pkg="$PKGV" --label package_id="$PKGV" \
  --label launch_id="$LAUNCH_ID" --label launch_mode=docker --label gpus="$GPUS" --label port="$PORT" \
  --label model_id="$(printf '%s' "$(realpath -m "$M")" | sha256sum | cut -c1-16)" \
  --network host --shm-size "$SHM_SIZE" \
  --device=/dev/kfd --device=/dev/dri --device=/dev/mkfd \
  --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "$MODELS_ROOT:$MODELS_ROOT:ro" -v "$M":/models/target:ro \
  -v "$CFGDIR":/line:ro -v "$CACHE":/cache \
  -e HIP_VISIBLE_DEVICES="$GPUS" -e PYTHONNOUSERSITE=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HOME=/cache/hf \
  -e TRITON_CACHE_DIR=/cache/triton -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
  -e SGLANG_ENABLE_SPEC_V2=1 -e SGLANG_USE_FUSED_TOPK_SOFTMAX=1 -e SGLANG_USE_LIGHTOP=1 \
  -e SGLANG_USE_CAUSAL_CONV1D=1 -e SGLANG_USE_AITER_LINEAR_ATTN=1 \
  --entrypoint python3 "$IMAGE" /line/runtime_check.py serve \
  --model-path /models/target --served-model-name qwen38 --trust-remote-code \
  --tp-size 4 --pp-size 1 --dtype bfloat16 \
  --context-length "$CTX" --max-total-tokens "$MAX_TOTAL_TOKENS" \
  --mem-fraction-static "$MEM_FRAC" --max-running-requests "$MAX_RUNNING_REQUESTS" \
  --max-mamba-cache-size 16 --chunked-prefill-size 4096 --max-prefill-tokens 8192 \
  --attention-backend fa3 --mm-attention-backend fa3 --page-size 64 \
  --speculative-algorithm NEXTN --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --mamba-scheduler-strategy extra_buffer --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --host "$HOST" --port "$PORT"

echo "20线已派发：$NAME GPU=$GPUS PORT=$PORT；就绪由公共Worker核验"
