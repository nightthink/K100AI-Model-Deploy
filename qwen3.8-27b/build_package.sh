#!/bin/bash
# ============================================================================
# 构建「拉起包」—— 一线一包。
#
#   bash deploy-kit/build_package.sh 09          # 只打 09 号线
#   bash deploy-kit/build_package.sh all         # 十条线各打一包
#   bash deploy-kit/build_package.sh 09 /out/dir
#
# 产出:  q38-kit-<NN>-<日期>.tar.gz
# 现场:  tar xzf q38-kit-09-*.tar.gz && cd q38-kit-09 && bash up.sh
#        （bash up.sh = 拉起本线；status/stop 同理；除镜像/权重外自包含）
# ============================================================================
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S="$HERE/scripts"; P="$HERE/patches"
SEL="${1:?用法: build_package.sh <NN|all> [输出目录]}"
OUT="${2:-$PWD}"
TS="$(date +%Y%m%d)"
# 溯源与确定性（发布器在净化副本里构建时无 .git，由环境显式传入）
SOURCE_REPO="${SOURCE_REPO:-$(basename "$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null || echo n/a)")}"
SOURCE_COMMIT="${SOURCE_COMMIT:-$(git -C "$HERE" rev-parse HEAD 2>/dev/null || echo n/a)}"
SOURCE_EPOCH="${SOURCE_EPOCH:-$(git -C "$HERE" log -1 --format=%ct 2>/dev/null || echo 0)}"
# 版本 = <YYYYMMDD>-g<Git短哈希>（同日多构建可区分；commit 未知时退化为纯日期）
if [ "$SOURCE_COMMIT" != n/a ]; then VER_BASE="$TS-g${SOURCE_COMMIT:0:7}"; else VER_BASE="$TS"; fi
# ★ 脏工作树可唯一标识（2026-09-22 修）：仅用 HEAD 时，改过源码却未提交的包会与
#   干净树产物**同版本不同内容**，而归属标签又以版本互证 ⇒ 会把不同包误认为同包。
#   故追加 -d<12hex>：由**实际进入该线包的**源码/文档/资产内容确定性计算（见 build_one）。
#   它不是伪造 commit —— commit 仍是真实 HEAD，摘要只补充「这次打进去的内容」。

COMMON_CORE="contract.sh lifecycle.sh launch.sh ensure_ready.sh fetch_hf_model.sh machine_prep.sh numa_bind.sh preflight_acs.sh"

build_one(){
  local NN="$1"
  local CFGDIR; CFGDIR=$(ls -d "$S/$NN"-* 2>/dev/null | head -1)
  [ -n "$CFGDIR" ] || { echo "✗ 无编号 $NN"; return 1; }
  local CFG; CFG=$(basename "$CFGDIR")
  local TMP; TMP=$(mktemp -d); trap 'rm -rf "$TMP"' RETURN
  local ROOT="$TMP/q38-kit-$NN"
  mkdir -p "$ROOT/common" "$ROOT/lib" "$ROOT/patches" "$ROOT/docs"

  # 骨架
  install -m0755 "$S/up.sh" "$ROOT/up.sh"
  echo "$CFG" > "$ROOT/.primary"
  echo "q38-kit-$NN PLACEHOLDER" > "$ROOT/VERSION"
  for f in $COMMON_CORE; do cp "$S/common/$f" "$ROOT/common/"; done
  cp -r "$S/lib/." "$ROOT/lib/"
  cp "$P/rccl-acs-topo/acs_clear_all.sh" "$P/rccl-acs-topo/acs-clear.service" "$ROOT/patches/"
  for _d in "$HERE"/docs/*.md; do [ -f "$_d" ] && cp "$_d" "$ROOT/docs/"; done
  cp -r "$CFGDIR" "$ROOT/$CFG"
  # ★ 标准性能测试：全部线同一个脚本、同一口径，随包分发，供 `bash up.sh benchmark` 调用
  # ★ 2026-09-17：按**候选路径**解析，两个仓都要能打包。
  #   私仓  $HERE=<repo>/deploy-kit          ⇒ 工具在 $HERE/../tests/
  #   公开仓 $HERE=<repo>/qwen3.8-27b        ⇒ 工具在顶层 $HERE/../bench/
  #   原先写死 $HERE/../tests/，公开仓里解析不到，`✗ 构建失败：01`。
  #   另：文档那行原带 `2>/dev/null || true`，拷不到也不吭声，包里会悄悄少一份文档——
  #   与发布器 BENCH_SRC 的静默跳过是同一种病，故一并改为**找不到就报错**。
  mkdir -p "$ROOT/bench"
  _pick(){ local c; for c in "$@"; do [ -f "$c" ] && { echo "$c"; return 0; }; done; return 1; }
  _SL=$(_pick "$HERE/../tests/standard_load.py" "$HERE/../bench/standard_load.py") \
    || { echo "✗ 找不到 standard_load.py（已试 ../tests/ 与 ../bench/）"; return 1; }
  cp "$_SL" "$ROOT/bench/standard_load.py"
  _SD=$(_pick "$HERE/../docs/标准性能测试.md" "$HERE/../bench/标准性能测试.md") \
    || { echo "✗ 找不到 标准性能测试.md（已试 ../docs/ 与 ../bench/）"; return 1; }
  cp "$_SD" "$ROOT/docs/"

  # 按线附件
  case "$NN" in
    01)
      cp -r "$P/model-1m-farm" "$ROOT/patches/model-1m-farm";;   # v2：0828树+AR，不再需要 dlhook2-sg
    03)
      cp "$P/hip-agent-filter/prebuilt/dlhook2.so" "$ROOT/dlhook2-sg.so"
      cp -r "$P/model-1m-farm" "$ROOT/patches/model-1m-farm";;
    04)
      cp -r "$P/model-1m-farm" "$ROOT/patches/model-1m-farm";;
    02)
      cp -r "$S/01-A-sglang-tp4" "$ROOT/01-A-sglang-tp4"
      cp -r "$P/model-1m-farm" "$ROOT/patches/model-1m-farm"
      cp "$S/common/router.py" "$S/common/serve_router.sh" "$ROOT/common/";;
    05|06)
      cp "$P/vllm-gdn-cache/"*.py "$P/vllm-triton-attn/"*.py "$ROOT/patches/";;
    07|08)
      cp "$P/vllm-gdn-cache/"*.py "$P/vllm-triton-attn/"*.py "$ROOT/patches/"
      cp "$P/hip-agent-filter/prebuilt/dlhook2.so" "$ROOT/dlhook2.so";;
    09|10|11|12)
      cp -r "$HERE/quant" "$ROOT/quant";;
    20)   # BW100四卡：固定模型农场、许可及对应历史实测资料
      cp -r "$P/model-1m-farm" "$ROOT/patches/model-1m-farm"
      cp "$HERE/../LICENSE" "$HERE/../THIRD_PARTY_NOTICES.md" "$ROOT/"
      cp -r "$HERE/../bench/20-bw100-20261210" "$ROOT/docs/20-bw100-20261210";;
    15)   # 0.5.18 基版 · TP4：1M 农场 + repair.py 提取件（0.5.18 上游未修 gfx928 paged-varlen）
      cp -r "$P/model-1m-farm" "$ROOT/patches/model-1m-farm"
      cp -r "$P/repair-from-0512" "$ROOT/patches/repair-from-0512";;
    16)   # 0.5.18 基版 · TP8 全 P2P：v4 补丁 + 1M 农场 + repair.py 提取件
      cp "$P/patch_v4.sh" "$ROOT/patches/"
      cp -r "$P/model-1m-farm" "$ROOT/patches/model-1m-farm"
      cp -r "$P/repair-from-0512" "$ROOT/patches/repair-from-0512";;
    13)   # bf16 TP8 全 P2P：v4 驱动补丁为硬前提，agent 过滤已退役 + 1M 农场
      cp "$P/patch_v4.sh" "$ROOT/patches/"
      cp -r "$P/model-1m-farm" "$ROOT/patches/model-1m-farm";;
    14)   # INT8 TP8 全 P2P：v4 驱动补丁为硬前提，agent 过滤已退役 + 量化配方
      cp "$P/patch_v4.sh" "$ROOT/patches/"
      cp -r "$HERE/quant" "$ROOT/quant";;
  esac

  # 包根 README：一句话 + 指向线内 README
  local ASSET_NOTE="除 **镜像** 与 **模型权重**（首次拉起自动获取）外自包含，目录中立。"
  [ "$NN" != 20 ] || ASSET_NOTE="镜像与固定revision模型权重须按线内说明预先准备；其余运行附件随包提供，不自动下载main分支。"
  cat > "$ROOT/README.md" <<EOF
# q38-kit-$NN（拉起包 · 一线一包）

本包只含 **$CFG** 这一条配置线。$ASSET_NOTE

\`\`\`bash
bash up.sh              # 拉起（体检→S1机器准备→S2..S8→真实请求冒烟）
bash up.sh GPUS=...     # 带参拉起（KEY=VAL 透传）
bash up.sh status       # 观察状态
bash up.sh stop         # 停止（S9 清场）
\`\`\`

配置详情（卡数/引擎/镜像URL/实测数据/硬性前提）见 [\`$CFG/README.md\`]($CFG/README.md)。
十步契约方法论见 \`docs/方案脚本规范-设计文档.md\`。升级：新包覆盖解包（勿 rm -rf，保留 triton 缓存目录）。
EOF

  # ── 剔除字节码缓存（2026-09-22 包闭合性测试查实）───────────────
  #   cp -r 会把开发机上的 __pycache__/*.pyc 一并打进包。.pyc 的 co_filename
  #   里写死**编译时的绝对路径**（/path/to/source/...），
  #   既把作者机目录随包外发，又会让现场报错栈指向不存在的路径；
  #   且它是可由 .py 重新生成的派生物，不该参与内容摘要。
  find "$ROOT" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
  find "$ROOT" -name '*.pyc' -delete 2>/dev/null || true

  # ── 内容摘要 → 最终版本（修 #9）────────────────────────────────
  #   对除 VERSION/MANIFEST.json 之外的全部包内文件，按相对路径排序后
  #   串联 "路径:sha256"，取 sha256 前 12 位。确定性：同内容必同摘要。
  local DIGEST
  DIGEST=$( cd "$ROOT" && find . -type f ! -name VERSION ! -name MANIFEST.json -print0 \
            | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-12 )
  VER="${VER_BASE}-d${DIGEST}"
  echo "q38-kit-$NN $VER" > "$ROOT/VERSION"

  # ── 通用机器可读清单 MANIFEST.json（消费方中立；自身不入 files；除自身外全量列举）──
  ROOT="$ROOT" NN="$NN" CFG="$CFG" VER="$VER" \
  SOURCE_REPO="$SOURCE_REPO" SOURCE_COMMIT="$SOURCE_COMMIT" \
  python3 - <<'PYEOF'
import hashlib, json, os, re, sys
from pathlib import Path

root = Path(os.environ["ROOT"])
nn, cfg, ver = os.environ["NN"], os.environ["CFG"], os.environ["VER"]
serve_path = root / cfg / "serve.sh"
# 多容器编排线（如 02）无单一 serve.sh：入口为该配置目录内 up.sh，引擎/模型字段降级为 null
serve = serve_path.read_text(encoding="utf-8", errors="replace") if serve_path.exists() else ""

def meta(tag, split=False):
    """收集 `# @tag 值` 行。split=True 时按空白拆成多项——
    @requires 语义上是**多个路径**，整串返回会让消费方无法逐项校验。"""
    out = []
    for line in serve.splitlines():
        m = re.match(rf"#\s*@{tag}[ \t]+(.*)", line)
        if m:
            v = m.group(1).strip()
            out.extend(v.split()) if split else out.append(v)
    return out

def resolve_num(token):
    """serve.sh 里的字面数字，或 VAR="${VAR:-默认}" 形式的默认值。"""
    if re.fullmatch(r"\d+", token):
        return int(token)
    m = re.fullmatch(r"\$\{?([A-Z_][A-Z0-9_]*)[:}-].*", token) or re.fullmatch(r"\$([A-Z_][A-Z0-9_]*)", token)
    if m:
        var = m.group(1)
        d = re.search(rf'{var}="\$\{{{var}:-(\d+)\}}"', serve)
        if d:
            return int(d.group(1))
    return None

engine = "sglang" if re.search(r"launch_server|sglang", serve) else ("vllm" if re.search(r"vllm", serve) else "unknown")
sm = re.search(r"--served-model-name[= ]+(\S+)", serve) or re.search(r"SERVED_MODEL_NAME=([A-Za-z0-9_.-]+)", serve)
served_model = sm.group(1).strip('"') if sm else None
cl = re.search(r"--context-length[= ]+(\S+)", serve) or re.search(r'\bCTX="\$\{CTX:-(\d+)\}"', serve)
context_length = resolve_num(cl.group(1).strip('"')) if cl else None

files = []
for p in sorted(x for x in root.rglob("*") if x.is_file()):
    rel = p.relative_to(root).as_posix()
    if rel == "MANIFEST.json":
        continue
    files.append({"path": rel, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})

manifest = {
    "schema_version": 1,
    "kit": {"id": f"q38-kit-{nn}", "line": nn, "version": ver},
    "source": {"repo": os.environ["SOURCE_REPO"], "commit": os.environ["SOURCE_COMMIT"]},
    "engine": engine,
    "entrypoints": {
        "orchestrated": "up.sh",
        "direct": ("common/launch.sh <config_dir> [KEY=VAL ...]" if serve else None),
    },
    "config_dir": cfg,
    "parameters": {
        "GPUS": "可见加速卡列表（逗号分隔，如 0,1,2,3）",
        "PORT": "服务监听端口",
        "NAME": "容器实例名",
    },
    "env_switches": {
        "SKIP_S2": "跳过镜像/权重自举获取（规范变量；离线现场必设 1）",
        "SKIP_FETCH": "SKIP_S2 的兼容别名",
        "MODELS_ROOT": "模型权重根目录（默认 /data/models）",
    },
    "requires": meta("requires", split=True),
    "served_model": served_model,
    "context_length": context_length,
    "files": files,
}
(root / "MANIFEST.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
PYEOF

  local PKG="$OUT/q38-kit-$NN-$VER.tar.gz"
  tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$SOURCE_EPOCH" \
      -C "$TMP" -c "q38-kit-$NN" | gzip -n > "$PKG"
  printf "✓ %-28s %6s  %3d 文件\n" "$(basename "$PKG")" "$(du -h "$PKG" | cut -f1)" "$(find "$ROOT" -type f | wc -l)"
  rm -rf "$TMP"; trap - RETURN
}

if [ "$SEL" = all ]; then
  for d in "$S"/[0-9][0-9]*-*/; do b=$(basename "$d"); build_one "${b%%-*}"; done
else
  build_one "$SEL"
fi
echo "现场用法: tar xzf q38-kit-<NN>-*.tar.gz && cd q38-kit-<NN> && bash up.sh"
