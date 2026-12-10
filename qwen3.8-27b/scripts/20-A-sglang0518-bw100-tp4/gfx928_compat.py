"""固定厂商构建的20线gfx928候选；只选择已有native入口，不复制内核。"""

from functools import wraps
import inspect


def install():
    """先核对两个类，再整体安装；不修改基类、构造器或设备分派缓存。"""
    from sglang.kernels.fused_op import BaseFusedOp
    from sglang.kernels.spec import KernelBackend
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers.layernorm import GemmaRMSNorm

    base_forward = BaseFusedOp.forward
    classes = ((GemmaRMSNorm, ("self", "x", "residual", "post_residual_addition")),
               (SiluAndMul, ("self", "x")))
    pending = []
    for cls, names in classes:
        if not issubclass(cls, BaseFusedOp):
            raise RuntimeError(f"gfx928接口不符：{cls.__name__}不是BaseFusedOp")
        native = cls.forward_native
        parameters = tuple(inspect.signature(native).parameters.values())
        if (tuple(p.name for p in parameters) != names or
                any(p.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD for p in parameters) or
                any(p.default is not None for p in parameters[2:])):
            raise RuntimeError(f"gfx928接口不符：{cls.__name__}.forward_native签名变化")
        current = cls.forward
        if getattr(current, "_q38_gfx928_native", None) is native:
            continue
        if current is not base_forward:
            raise RuntimeError(f"gfx928接口不符：{cls.__name__}.forward已有其他改写")
        pending.append((cls, native))

    for cls, native in pending:
        @wraps(base_forward)
        def forward(self, *args, backend=None, **kwargs):
            if backend is not None and backend is not KernelBackend.TORCH:
                raise RuntimeError("gfx928局部入口不接受冲突backend")
            return base_forward(self, *args, backend=KernelBackend.TORCH, **kwargs)

        forward._q38_gfx928_native = native
        cls.forward = forward
    return tuple(cls.__name__ for cls, _ in classes)
