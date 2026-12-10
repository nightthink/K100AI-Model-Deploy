#!/bin/bash
# SPDX-License-Identifier: MIT
# S9定向回归：真实包入口配合伪Docker/KFD，不访问GPU、网络或宿主准备入口。
# 用法：bash test_stop.sh <已解包的01/13/17/18/19/20包目录>
set -u
PKG="${1:?请提供已解包的单线包目录}"
LINE=$(cut -c1-2 "$PKG/.primary")
case "$LINE" in
  01|13|18|19) MODEL=Qwen3.8-27B-1M;;
  17) MODEL=Qwen3.8-27B;;
  20) MODEL=Qwen3.8-27B-37561816e66b-1M;;
  *) echo "本测试只覆盖合同入口线01/13/17/18/19/20"; exit 2;;
esac
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
K="$W/kit"; BIN="$W/bin"; SD="$W/state"
mkdir -p "$K/common" "$BIN" "$SD"
cp "$PKG/up.sh" "$PKG/VERSION" "$PKG/.primary" "$K/"
cp "$PKG/common/contract.sh" "$PKG/common/lifecycle.sh" "$K/common/"
cp -r "$PKG/lib" "$K/lib"
CFG=$(<"$PKG/.primary"); cp -r "$PKG/$CFG" "$K/"
export TEST_PRESENT="$W/present" TEST_STOPPED="$W/stopped" TEST_OTHER="$W/other"
export TEST_ACTIONS="$W/actions" TEST_SPAWNED="$W/spawned" TEST_OTHER_PID="$$"
export TEST_NAME=01ma.cli-model-svc-stop-fixture TEST_GPUS=0,1,2,3 TEST_LINE="$LINE"
export TEST_PORT=8117 TEST_LID=owned-launch TEST_PUBLISHER=01ma
export TEST_PACKAGE="$(cut -d' ' -f2 "$K/VERSION")"
export TEST_MODEL_ID="$(printf '%s' "$(realpath -m "$W/models/$MODEL")" | sha256sum | cut -c1-16)"
cat > "$BIN/docker" <<'FD'
#!/bin/bash
case "$1" in
  info) exit 0;;
  ps) if [ -f "$TEST_PRESENT" ]; then
        case " $* " in *" -a "*) echo "$TEST_NAME";; *) [ -f "$TEST_STOPPED" ] || echo "$TEST_NAME";; esac
      fi;;
  inspect)
    [ -f "$TEST_PRESENT" ] || exit 1
    case " $* " in *" $TEST_NAME "*) ;; *) exit 1;; esac
    case "$*" in
      *State.Running*) echo true;;
      *State.Pid*) echo 2147483000;;
      *Config.Cmd*) echo "serve --port $TEST_PORT";;
      *Config.Env*) echo "HIP_VISIBLE_DEVICES=$TEST_GPUS";;
      *'"publisher"'*) echo "$TEST_PUBLISHER";;
      *'"package_id"'*) echo "$TEST_PACKAGE";;
      *'"launch_id"'*) echo "$TEST_LID";;
      *'"model_id"'*) echo "$TEST_MODEL_ID";;
      *'"line"'*) echo "$TEST_LINE";;
      *'"gpus"'*) echo "$TEST_GPUS";;
      *'"port"'*) echo "$TEST_PORT";;
      *'"launch_mode"'*) echo docker;;
    esac;;
  top) printf 'PID\n2147483000\n2147483001\n';;
  update) echo "update $*" >> "$TEST_ACTIONS";;
  stop) echo "stop $*" >> "$TEST_ACTIONS"
        [ "$TEST_STOP_FAIL" = 0 ] || exit 1; touch "$TEST_STOPPED";;
  rm) echo "rm $*" >> "$TEST_ACTIONS"
      [ "$TEST_REMOVE_FAIL" = 0 ] || exit 1
      rm -f "$TEST_PRESENT" "$TEST_STOPPED" "$TEST_OTHER";;
  *) echo "测试不支持此Docker动作：$1" >&2; exit 97;;
esac
FD
cat > "$BIN/ls" <<'FL'
#!/bin/bash
if [ "${1%/}" = /sys/class/kfd/kfd/proc ]; then
  [ ! -f "$TEST_OTHER" ] || echo "$TEST_OTHER_PID"
  [ "$TEST_KFD_PENDING" = 0 ] || echo 2147483001
  exit 0
fi
exec /usr/bin/ls "$@"
FL
cat > "$BIN/nohup" <<'FN'
#!/bin/bash
echo "已派发 $*" >> "$TEST_SPAWNED"
FN
printf '#!/bin/bash\nexec "$@"\n' > "$BIN/setsid"
printf '#!/bin/bash\nprintf 200\n' > "$BIN/curl"
printf '#!/bin/bash\nexit 1\n' > "$BIN/sudo"
for f in ss netstat; do printf '#!/bin/bash\nexit 0\n' > "$BIN/$f"; done
chmod +x "$BIN"/*
. "$K/common/lifecycle.sh"
N=0; RC=0
chk(){ N=$((N+1)); if [ "$2" = "$3" ]; then echo "✓ $LINE · $1"; else echo "✗ $LINE · $1：实测[$2]，须[$3]"; RC=1; fi; }
UP(){ (unset LAUNCH_ID LC_UP_SH LAUNCH_CALLBACK; PATH="$BIN:$PATH" MODELS_ROOT="$W/models" LC_STATE_DIR="$SD" bash "$K/up.sh" "$@" 2>&1); }
field(){ HERE="$K" LC_STATE_DIR="$SD" lc_read_snapshot_field "$TEST_PORT" state; }
reset_case(){
  rm -f "$SD"/* "$TEST_STOPPED"
  touch "$TEST_PRESENT" "$TEST_OTHER"; : > "$TEST_ACTIONS"; : > "$TEST_SPAWNED"
  export TEST_PUBLISHER=01ma TEST_STOP_FAIL=0 TEST_REMOVE_FAIL=0 TEST_KFD_PENDING=0 STOP_TIMEOUT=1
  HERE="$K" LC_STATE_DIR="$SD" lc_write_snapshot "$TEST_PORT" "$TEST_LID" fixture "${1:-READY}" 0 fixture "GPUS=$TEST_GPUS"
}

reset_case
o=$(UP stop "NAME=$TEST_NAME" "PORT=$TEST_PORT"); r=$?
chk "已互证目标停止返回STOPPED" "$r" 51
chk "目标容器已移除" "$([ -f "$TEST_PRESENT" ] && echo 在 || echo 无)" 无
chk "停止完成后才写STOPPED快照" "$(field)" STOPPED
chk "先优雅停止而非强制删除" "$(grep -c '^stop ' "$TEST_ACTIONS")" 1
chk "未使用rm -f" "$(grep -c '^rm .* -f' "$TEST_ACTIONS")" 0

reset_case; export TEST_PUBLISHER=foreign
o=$(UP stop "PORT=$TEST_PORT"); r=$?
chk "未知发布方失败关闭" "$r" 61
chk "未知目标保持原样" "$([ -f "$TEST_PRESENT" ] && echo 在 || echo 无)" 在
o=$(UP restart "PORT=$TEST_PORT"); r=$?
chk "重启也不删除未知目标" "$r" 61
chk "未知目标未被重启替换" "$([ -f "$TEST_PRESENT" ] && echo 在 || echo 无)" 在

for failure in stop remove pending; do
  reset_case
  case "$failure" in stop) export TEST_STOP_FAIL=1;; remove) export TEST_REMOVE_FAIL=1;; pending) export TEST_KFD_PENDING=1;; esac
  o=$(UP stop "PORT=$TEST_PORT"); r=$?
  chk "$failure · 停止或资源归还失败透传" "$r" 1
  chk "$failure · 不提前写STOPPED" "$(field)" READY
  if [ "$failure" = pending ]; then
    # 他者同时退出后总数已回落，但目标子进程仍占KFD，不能据计数判成功。
    o=$(UP stop "PORT=$TEST_PORT"); r=$?
    chk "容器已删但孤儿KFD仍在时重试不报成功" "$r" 1
    export TEST_KFD_PENDING=0
    o=$(UP stop "PORT=$TEST_PORT"); r=$?
    chk "目标资源归还后才完成停止" "$r" 51
  fi
done

for mode in recreate migrate; do
  for result in success stop_failure remove_failure kfd_pending; do
    state=FAILED; target="$TEST_PORT"
    [ "$mode" != migrate ] || { state=READY; target=8118; }
    reset_case "$state"
    case "$result" in stop_failure) export TEST_STOP_FAIL=1;; remove_failure) export TEST_REMOVE_FAIL=1;; kfd_pending) export TEST_KFD_PENDING=1;; esac
    o=$(UP start "GPUS=$TEST_GPUS" "PORT=$target"); r=$?
    if [ "$result" = success ]; then
      for ((i=0; i<100; i++)); do [ -s "$TEST_SPAWNED" ] && break; sleep 0.01; done
      chk "$mode · 资源归还后允许新生命周期" "$r" 20
      chk "$mode · 仅派发一个Worker" "$(wc -l < "$TEST_SPAWNED")" 1
    else
      chk "$mode/$result · 失败透传" "$r" 1
      chk "$mode/$result · 失败后不派发Worker" "$([ -s "$TEST_SPAWNED" ] && echo 有 || echo 无)" 无
    fi
  done
done
reset_case; export TEST_STOP_FAIL=1
o=$(UP restart "PORT=$TEST_PORT"); r=$?
chk "重启停止失败时保留失败退出码" "$r" 1
chk "重启停止失败时不派发Worker" "$([ -s "$TEST_SPAWNED" ] && echo 有 || echo 无)" 无
echo "════ $LINE · $N项，$([ "$RC" = 0 ] && echo 全部通过 || echo 有失败) ════"
exit "$RC"
