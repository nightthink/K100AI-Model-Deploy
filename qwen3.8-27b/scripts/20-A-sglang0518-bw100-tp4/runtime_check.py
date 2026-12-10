"""20线固定模型完整性与厂商运行时自证；不修改模型或安装包。"""

import copy
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import runpy
import sys


REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
RUNTIME = {
    "sglang": "0.5.18+dtk2604.torch2110.2610211227.g414c32",
    "torch": "2.11.0+dtk2604.2610211125.ga346d2",
    "transformers": "5.12.1",
    "triton": "3.6.0+dtk2604.torch2110.2610171646.g46f0be",
    "aiter": "0.1.7+dtk2604.torch2110.2610212257.g57929e",
}
BOOTSTRAP_ENV = "Q38_LINE20_GFX928_BOOTSTRAP"


def verify_model(base, farm, manifest):
    """逐文件验证固定清单，并确认派生农场只改四处YaRN配置。"""
    base, farm = Path(base).resolve(strict=True), Path(farm).resolve(strict=True)
    if manifest.get("repo_id") != "Qwen/Qwen3.8-27B" or manifest.get("revision") != REVISION:
        raise ValueError("20线模型清单不是指定的官方revision")
    rows = manifest["files"]
    names = [row["name"] for row in rows]
    if not names or len(set(names)) != len(names):
        raise ValueError("模型清单为空或文件重复")
    for row in rows:
        name, size = row["name"], row["size"]
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("模型清单包含非顶层文件")
        path = base / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"原始模型文件缺失、不是普通文件或大小不符：{name}")
        lfs = row.get("lfs_sha256")
        digest = hashlib.sha256() if lfs else hashlib.sha1()
        if not lfs:
            digest.update(b"blob " + str(size).encode() + b"\0")
        with path.open("rb") as source:
            for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != (lfs or row["blob_id"]):
            raise ValueError(f"原始模型文件完整哈希不符：{name}")
        # 复用的农场生成器不复制隐藏文件；它们仍须在原始制品中通过验证。
        if name != "config.json" and not name.startswith("."):
            link = farm / name
            if not link.is_symlink() or link.resolve(strict=True) != path:
                raise ValueError(f"农场文件未绑定指定原始制品：{name}")

    shards = {name for name in names if name.endswith(".safetensors")}
    index = json.loads((base / "model.safetensors.index.json").read_text())
    if not shards or set(index["weight_map"].values()) != shards:
        raise ValueError("权重索引与固定清单分片集合不一致")
    for directory in (base, farm):
        if {path.name for path in directory.glob("*.safetensors")} != shards:
            raise ValueError("模型目录存在清单外或缺失的权重分片")

    original = json.loads((base / "config.json").read_text())
    expected = copy.deepcopy(original)
    text = expected["text_config"]
    text["max_position_embeddings"] = 1000000
    text["rope_parameters"].update(rope_type="yarn", factor=4.0,
                                   original_max_position_embeddings=262144)
    config_path = farm / "config.json"
    if config_path.is_symlink() or json.loads(config_path.read_text()) != expected:
        raise ValueError("农场配置不是仅有四处已批准YaRN变化的派生配置")
    return {"revision": REVISION, "verified_files": len(rows), "tensor_shards": len(shards),
            "weight_bytes": sum(row["size"] for row in rows if row["name"] in shards),
            "base": str(base), "farm": str(farm)}


def runtime_versions():
    versions = {name: metadata.version(name) for name in RUNTIME}
    if versions != RUNTIME:
        raise RuntimeError(f"20线厂商发行身份不符：{versions}")
    return versions


def hcu_platform(torch):
    """平台属于实际可见四卡，不从HIP可用或非gfx928反推BW100。"""
    platform = {"hip": torch.version.hip, "cuda": torch.version.cuda,
                "visible_devices": torch.cuda.device_count()}
    if not platform["hip"] or platform["cuda"] is not None or platform["visible_devices"] != 4:
        raise RuntimeError(f"20线要求HCU运行时且恰好可见四卡，实际为{platform}")
    devices = []
    for index in range(4):
        properties = torch.cuda.get_device_properties(index)
        name = str(getattr(properties, "name", "")).strip()
        architecture = str(getattr(properties, "gcnArchName", "")).strip()
        arch = architecture.split(":", 1)[0]
        if not name or not re.fullmatch(r"gfx[0-9a-f]+", arch):
            raise RuntimeError("20线设备型号或gcnArchName缺失／格式不符")
        devices.append({"name": name, "gcnArchName": architecture, "arch": arch})
    arches = {device["arch"] for device in devices}
    names = {device["name"].casefold() for device in devices}
    if len(arches) != 1 or len(names) != 1:
        raise RuntimeError(f"20线不接受混合卡组：{devices}")
    is_bw100 = bool(re.search(r"\bBW100\b", devices[0]["name"], re.IGNORECASE))
    if arches == {"gfx928"} and not is_bw100:
        profile = "gfx928"
    elif is_bw100 and arches != {"gfx928"}:
        profile = "bw100"
    else:
        raise RuntimeError(f"20线未支持或身份矛盾的卡组：{devices}")
    return {**platform, "profile": profile, "devices": devices}


def gfx928_arguments(arguments):
    """只转换文本／draft后端；保留多模态、投机、graph、分页等原参数。"""
    flags = {"--attention-backend", "--prefill-attention-backend",
             "--decode-attention-backend", "--speculative-draft-attention-backend"}
    result, seen = [], set()
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        flag, separator, value = argument.partition("=")
        if flag not in flags:
            result.append(argument)
            index += 1
            continue
        if not separator:
            index += 1
            if index == len(arguments):
                raise RuntimeError(f"20线后端参数缺值：{flag}")
            value = arguments[index]
        if value not in ("fa3", "triton"):
            raise RuntimeError(f"gfx928不接受未确认的后端选择：{flag}={value}")
        result.extend((flag, "triton"))
        seen.add(flag)
        index += 1
    for flag in ("--attention-backend", "--speculative-draft-attention-backend"):
        if flag not in seen:
            result.extend((flag, "triton"))
    return result


def install_gfx928():
    from gfx928_compat import install

    classes = install()
    print("Q38_GFX928_COMPAT=" + json.dumps({"pid": os.getpid(), "classes": classes,
          "scope": "仅进程内入口，非GPU执行证明"}, ensure_ascii=False), flush=True)


def serve(arguments):
    print("Q38_RUNTIME_VERSION=" + json.dumps(runtime_versions(), ensure_ascii=False), flush=True)
    import torch

    platform = hcu_platform(torch)
    print("Q38_HCU_PLATFORM=" + json.dumps(platform, ensure_ascii=False), flush=True)
    profile = platform["profile"]
    print("Q38_LINE20_ATTENTION_REQUEST=" + json.dumps({"profile": profile,
          "text": "fa3" if profile == "bw100" else "triton",
          "authority": "启动请求，非实际内核执行证明"}, ensure_ascii=False), flush=True)
    if profile == "bw100":
        # BW100保留原厂商CLI及参数，不装载gfx928入口。
        os.environ.pop(BOOTSTRAP_ENV, None)
        return os.execv(sys.executable, [sys.executable, "-m", "sglang.launch_server", *arguments])

    arguments = gfx928_arguments(arguments)
    install_gfx928()
    previous_argv = sys.argv
    previous_bootstrap = os.environ.get(BOOTSTRAP_ENV)
    os.environ[BOOTSTRAP_ENV] = "1"
    sys.argv = [str(Path(__file__).resolve()), *arguments]
    try:
        # 不替换主模块：spawn仍从本文件重入；厂商入口负责其原有清理和退出。
        runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=False)
    finally:
        sys.argv = previous_argv
        if previous_bootstrap is None:
            os.environ.pop(BOOTSTRAP_ENV, None)
        else:
            os.environ[BOOTSTRAP_ENV] = previous_bootstrap


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "verify":
        manifest = json.loads(Path(__file__).with_name("model-manifest.json").read_text())
        result = verify_model(sys.argv[2], sys.argv[3], manifest)
        print("Q38_MODEL_ARTIFACT=" + json.dumps(result, ensure_ascii=False), flush=True)
    elif len(sys.argv) > 2 and sys.argv[1] == "serve":
        serve(sys.argv[2:])
    else:
        raise ValueError("用法：runtime_check.py verify <原始模型> <农场>，或 serve <厂商启动参数>")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        print(f"20线自证失败：{error}", file=sys.stderr, flush=True)
        sys.exit(1)
elif __name__ == "__mp_main__" and os.environ.get(BOOTSTRAP_ENV) == "1":
    # fork继承已装载入口；spawn／forkserver重入后仅装载，不再次启动服务器。
    install_gfx928()
