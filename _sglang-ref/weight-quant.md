# SGLang 权重量化源码简报 · Task5 2.4 用

> 全部引用来自 **sgl-project/sglang@a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2**（2026-11-15T12:12:21Z）。

## 0. 结论速览

1. **注册表在 `layers/quantization/__init__.py`，不是 `QUANTIZATION_METHODS` 一开始就全量**：
   `BASE_QUANTIZATION_METHODS` 有 **28 个 builtin 键**，再按平台追加 → 最终 `QUANTIZATION_METHODS = {**BASE_QUANTIZATION_METHODS}`。
2. **在 CUDA 上实际可用 29 个键**（28 + 平台追加的 `mxfp4`）。
   **注意 `gptq` 在 CUDA 上不可用**——只有 `gptq_marlin`；裸 `gptq` 只注册在 CPU / HIP / NPU / XPU 上，
   源码注释直白："Plain GPTQ is CUDA-only in name: the kernel is gone"（`__init__.py:122`）。
3. **三层抽象**：`QuantizationConfig`（策略/描述）→ `QuantizeMethodBase`（每层怎么建权重/怎么 forward）→
   `LinearMethodBase` / `FusedMoEMethodBase`（dense / MoE 两个具体分支）；
   另有 `BaseKVCacheMethod` 家族（`Fp8KVCacheMethod`、`ModelOptFp8KVCacheMethod`）把 KV 量化和权重量化接在同一套 config 上。
4. **awq / gptq 已被重构成包**（`quantization/awq/{__init__,awq.py,schemes/*}`、`quantization/gptq/...`），
   所以网上"从 `awq.py` 单文件读实现"的做法在这个 SHA 上会 404。

## 1. `QUANTIZATION_METHODS` 全列表（原文 + 计数）

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/layers/quantization/__init__.py:65-94
BASE_QUANTIZATION_METHODS: Dict[str, Type[QuantizationConfig]] = {
    "fp8": Fp8Config,
    "mxfp8": Fp8Config,
    "minimax_m3_nvfp4": MiniMaxM3Nvfp4Config,
    "blockwise_int8": BlockInt8Config,
    "modelopt": ModelOptFp8Config,  # Auto-detect, defaults to FP8
    "modelopt_fp8": ModelOptFp8Config,
    "modelopt_fp4": ModelOptFp4Config,
    "nvfp4_online": NvFp4OnlineConfig,
    "modelopt_mixed": ModelOptMixedPrecisionConfig,
    "w8a8_int8": W8A8Int8Config,
    "w8a8_fp8": W8A8Fp8Config,
    "awq": AWQConfig,
    "awq_marlin": AWQMarlinConfig,
    "bitsandbytes": BitsAndBytesConfig,
    "gguf": GGUFConfig,
    "gptq_marlin": GPTQMarlinConfig,
    "moe_wna16": MoeWNA16Config,
    "compressed-tensors": CompressedTensorsConfig,
    "w4afp8": W4AFp8Config,
    "petit_nvfp4": PetitNvFp4Config,
    "quark": QuarkConfig,
    "quark_mxfp4": QuarkConfig,
    "auto-round": AutoRoundConfig,
    "auto-round-int8": W8A8Int8Config,
    "modelslim": ModelSlimConfig,
    "quark_int4fp8_moe": QuarkInt4Fp8Config,
    "humming": HummingConfig,
    "mxfp_w4a8": Mxfp4W4A8Config,
}
```

**数一下：28 个键。** 平台增量（按源码顺序）：

| 条件 | 追加/覆盖的键 | 行 |
|---|---|---|
| `is_cpu() or is_cuda() or is_gfx95_supported or is_xpu()` | `mxfp4` → `Mxfp4Config` | 101-106 |
| `is_npu()` | `gptq` → `GPTQAscendConfig`；`mxfp4` **覆盖**为 `Mxfp4W4A4Config`（W4A4） | 109-118 |
| `is_cpu()` | `gptq` → `CPUGPTQConfig` | 121-130 |
| `is_hip()` | `gptq` → `GPTQConfig` | 133-138 |
| `is_xpu()` | `gptq` → `GPTQXPUConfig`，`awq` → `AWQXPUConfig` | 141-147 |
| `is_mps()` | `mlx_q4`, `mlx_q8` → `MlxQuantizationConfig` | 150-156 |

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/layers/quantization/__init__.py:169
QUANTIZATION_METHODS = {**BASE_QUANTIZATION_METHODS}
```

→ **CUDA（我们 4090 D 的场景）：28 + 1（`mxfp4`）= 29 个可用键**。
→ **NPU 上 `mxfp8` 键存在但指向 `Fp8Config`，而 `mxfp4` 被换成 W4A4 实现**（同名不同语义，容易踩坑）。

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/layers/quantization/__init__.py:121-130
if is_cpu():
    # Plain GPTQ is CUDA-only in name: the kernel is gone, but the Intel AMX
    # path below is untouched. ``get_quantization_config`` rejects anything
    # missing from this registry before it can consult CPU_QUANTIZATION_METHODS,
    # so the key has to exist here for the CPU path to stay reachable.
    BASE_QUANTIZATION_METHODS.update(
        {
            "gptq": CPUGPTQConfig,
        }
    )
```

## 2. 三层（其实是四层）抽象

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/layers/quantization/base_config.py
 24| class QuantizeMethodBase(ABC):
 27|     def create_weights(
 36|     def apply(self, layer, *args, **kwargs) -> torch.Tensor:
 42|     def process_weights_after_loading(self, layer: nn.Module) -> None:
 49|     def restore_weights_before_loading(self, layer: nn.Module) -> None:
 57| class LinearMethodBase(QuantizeMethodBase):
 60|     def create_weights(
 86|     def apply(
 97| class FusedMoEMethodBase(QuantizeMethodBase):
100|     def create_weights(
111|     def create_moe_runner(
116|     def get_moe_runner_backend(
126|     def get_moe_routing_method_type(
133|     def apply(
140|     def get_triton_quant_info(self, layer: torch.nn.Module) -> TritonMoeQuantInfo:
153|     def get_moe_quant_info(
163| class QuantizationConfig(ABC):
171|     def __init__(self):
176|     def update_packed_modules_mapping(self, mapping)
180|     def get_name(self) -> str:
185|     def get_supported_act_dtypes(self) -> List[torch.dtype]:
191|     def get_min_capability(cls) -> int:
202|     def get_config_filenames() -> List[str]:
208|     def from_config(cls, config: Dict[str, Any]) -> QuantizationConfig:
213|     def override_quantization_method(cls, hf_quant_cfg, user_quant) -> Optional[str]:
257|     def get_from_keys(config, keys) -> Any:
267|     def get_from_keys_or(config, keys, default) -> Any:
275|     def get_quant_method(
289|     def is_linear_unquantized(self, prefix: str) -> bool:
304|     def get_scaled_act_names(self) -> List[str]:
311|     def apply_weight_name_mapper(self, hf_to_sglang_mapper: WeightsMapper):
```

分工（一句话）：

| 层 | 回答什么问题 | 关键方法 |
|---|---|---|
| `QuantizationConfig` | 「这个 checkpoint 用哪种量化？支持什么 dtype/算力？每层该用什么 method？」 | `from_config` / `override_quantization_method` / `get_quant_method` |
| `QuantizeMethodBase` | 「这一层怎么建参数、怎么做 forward、加载后要不要变换权重」 | `create_weights` / `apply` / `process_weights_after_loading` / `restore_weights_before_loading` |
| `LinearMethodBase` | dense/Linear 分支（含 quant 的 GEMM 调用） | 同上，签名特化 |
| `FusedMoEMethodBase` | MoE 分支（多了 MoE runner 的选择） | `create_moe_runner` / `get_moe_runner_backend` / `get_moe_quant_info` |

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/layers/quantization/base_config.py:163-198（节选）
class QuantizationConfig(ABC):
    """Base class for quantization configs."""

    weight_block_size: Optional[List[int]] = None
    # None means the global default applies; a config sets it to decide for
    # itself whether its MXFP8 weights are converted to block-FP8 at load.
    convert_mxfp8_to_block_fp8: Optional[bool] = None

    def __init__(self):
        super().__init__()
        # mapping is updated by models as they initialize
        self.packed_modules_mapping: Dict[str, List[str]] = dict()
    ...
    @classmethod
    @abstractmethod
    def get_min_capability(cls) -> int:
        """Minimum GPU capability to support the quantization method.

        E.g., 70 for Volta, 75 for Turing, 80 for Ampere.
        This requirement is due to the custom CUDA kernels used by the
        quantization method.
        """
        raise NotImplementedError()
```

## 3. 各方法的注册名与核心类（以本 SHA 源码为准）

| 注册名 | Config 类 | 文件 | 核心 method 类 |
|---|---|---|---|
| `fp8` | `Fp8Config`(:267) | `fp8.py` | `Fp8LinearMethod`(:507)、`Fp8MoEMethod`(:1631)、**`Fp8KVCacheMethod`(:3780)** |
| `mxfp8` | `Fp8Config`（同一个类） | `fp8.py` | 同上 |
| `mxfp4` | `Mxfp4Config`(:295) | `mxfp4.py` | `Mxfp4MoEMethod`(:374)、`Mxfp4DynamicQuantMoEMethod`(:1765) |
| `awq` / `awq_marlin` | `AWQConfig` / `AWQMarlinConfig`（从 `awq` **包**导入） | `quantization/awq/` | `awq/schemes/{awq_linear,awq_marlin,awq_moe,awq_cpu}.py` |
| `gptq_marlin`（CUDA 上唯一可用的 GPTQ 键） | `GPTQMarlinConfig` | `quantization/gptq/` | `gptq/schemes/{gptq_linear,gptq_marlin,gptq_moe,gptq_cpu}.py` |
| `gptq`（仅 CPU/HIP/NPU/XPU） | `CPUGPTQConfig` / `GPTQConfig` / `GPTQAscendConfig` / `GPTQXPUConfig` | 同上 | 同上 |
| `w8a8_int8` / `auto-round-int8` | `W8A8Int8Config` | `w8a8_int8.py` | — |
| `w8a8_fp8` | `W8A8Fp8Config` | `w8a8_fp8.py` | — |
| `modelopt` / `modelopt_fp8` | `ModelOptFp8Config`(:426) | `modelopt_quant.py` | `ModelOptFp8LinearMethod`(:531)、`ModelOptFp8MoEMethod`(:1143)、**`ModelOptFp8KVCacheMethod`(:703)** |
| `modelopt_fp4` | `ModelOptFp4Config`(:1522) | `modelopt_quant.py` | `ModelOptFp4LinearMethod`(:1816)、`ModelOptNvFp4A16LinearMethod`(:2232)、`ModelOptNvFp4FusedMoEMethod`(:2408)、`ModelOptNvFp4EmbeddingMethod`(:716) |
| `modelopt_mixed` | `ModelOptMixedPrecisionConfig`(:818)；另有 `HybridFp8NvFp4Config`(:1777) | `modelopt_quant.py` | — |
| `blockwise_int8` | `BlockInt8Config` | `blockwise_int8.py` | — |
| `compressed-tensors` | `CompressedTensorsConfig` | `compressed_tensors/` | — |
| `bitsandbytes` / `gguf` | `BitsAndBytesConfig` / `GGUFConfig` | 同名文件 | — |
| 其余（`w4afp8`/`petit_nvfp4`/`quark*`/`auto-round`/`modelslim`/`humming`/`mxfp_w4a8`/`nvfp4_online`/`minimax_m3_nvfp4`/`moe_wna16`） | 见 `__init__.py:65-94` 一一对应 | 同名文件 | — |

**KV cache 量化与权重量化的接合点**：`Fp8KVCacheMethod`（`fp8.py:3780`）与
`ModelOptFp8KVCacheMethod`（`modelopt_quant.py:703`）都是 `BaseKVCacheMethod` 的子类
（`BaseKVCacheMethod` 是 `QuantizeMethodBase` 的 KV 分支，命名在 `kv_cache.py`）。
→ 也就是说 `--quantization modelopt_fp8` 这类启动方式会**顺带**决定 KV cache 的 quant method
（回想 `kv_cache_dtype.py:44-50`：`auto` 时会读 `quant_config.kv_cache_quant_algo`），
这是 Task5 2.3 与 2.4 之间真实的耦合，写笔记时值得点出来。

## 4. `awq_dequantize` / `gptq_gemm` 在 kernel 侧的位置（部分未取到）

两条事实：

**(a) awq/gptq 已从单文件变成包**（本 SHA 的 tree 实测）：

```
python/sglang/srt/layers/quantization/awq/__init__.py
python/sglang/srt/layers/quantization/awq/awq.py
python/sglang/srt/layers/quantization/awq/schemes/{__init__,awq_cpu,awq_linear,awq_marlin,awq_moe,awq_scheme}.py
python/sglang/srt/layers/quantization/gptq/{__init__,gptq.py}
python/sglang/srt/layers/quantization/gptq/schemes/{gptq_cpu,gptq_linear,gptq_marlin,gptq_moe,gptq_scheme}.py
```

**(b) 对应的 kernel wrapper 在 in-tree 的 `sglang/kernels/ops/quantization/`**，而不是全在外部 `sgl_kernel` 包里：

```
python/sglang/kernels/ops/quantization/awq_dequantize.py
python/sglang/kernels/ops/quantization/awq_marlin_repack.py
python/sglang/kernels/ops/quantization/awq_triton.py
python/sglang/kernels/ops/quantization/gptq_marlin_repack.py
python/sglang/kernels/ops/quantization/gptq_triton.py
python/sglang/srt/hardware_backend/gpu/quantization/{awq_kernels,gptq_kernels,gptq_triton_kernels}.py
```

唯一抓到的 `sgl_kernel` 直接 import 例子（MoE 侧）：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/layers/quantization/mxfp4.py:1648
            from sgl_kernel import fused_experts as sgl_fused_experts
```

> ⚠️ **未取到**：`awq.py` / `gptq.py` 的**文件内容**（含 `from sgl_kernel import awq_dequantize, ...` 的确切行号）。
> 已尝试：`curl https://raw.githubusercontent.com/sgl-project/sglang/a51b0e2.../quantization/awq.py` →
> 返回 14 字节 body（`404: Not Found`，因为真实路径是 `quantization/awq/awq.py`）；
> 随后对 `awq/awq.py`、`awq/__init__.py` 的请求全部 `HTTP 000`（curl 失败/网络瞬时不通，非 404）。
> **所以不要引"awq_dequantize 在 sgl_kernel 的第 N 行"这种话**；要引就引 `__init__.py:9-14`（AWQ 四个 config 的导入）
> 与上面 (a)(b) 的路径事实。

## 5. 权重加载时如何识别 HF checkpoint 的 quant config

三步分派（全部在 `layers/quantization/__init__.py` + `base_config.py`）：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/layers/quantization/__init__.py:172-196
def get_quantization_config(quantization: str) -> Type[QuantizationConfig]:
    if quantization not in QUANTIZATION_METHODS:
        raise ValueError(
            f"Invalid quantization method: {quantization}. "
            f"Available methods: {list(QUANTIZATION_METHODS.keys())}"
        )
    from sglang.srt.utils import is_cpu

    if is_cpu() and cpu_has_amx_support():
        if quantization not in CPU_QUANTIZATION_METHODS:
            raise ValueError(...)
        else:
            return CPU_QUANTIZATION_METHODS[quantization]

    if current_platform.is_out_of_tree():
        config = current_platform.get_quantization_config(quantization)
        # If the platform has a quantization config, use it else use the default
        if config is not None:
            return config

    return QUANTIZATION_METHODS[quantization]
```

对应到「`config.json` 的 `quantization_config` 怎么变成 method」：

1. 读出 HF checkpoint 的 `quantization_config.quant_method`（值形如 `"fp8"`、`"awq"`、`"gptq"`、`"compressed-tensors"`、`"modelopt"`）→ 作为 `quantization` 字符串；
2. `get_quantization_config(name)` 在注册表里查到 **Config 类**（`__init__.py:172-196`）；
3. 该类用 `from_config(config_dict)` 构造实例（`base_config.py:208` 的 abstractmethod），
   复杂情况先走 `override_quantization_method(hf_quant_cfg, user_quant)`（`base_config.py:213`）做改写
   —— `base_config.py:223` 还有一个专门的 `_modelopt_override_quantization_method`；
4. 每层的 method 由 `config.get_quant_method(layer, prefix)` 给出（`base_config.py:275`），
   中途可用 `is_linear_unquantized(prefix)`（`:289`）把某些层排除在量化之外（比如 lm_head）；
5. 权重加载后统一调用 `process_weights_after_loading(layer)`（`base_config.py:42`）做 repack/scale 融合。

> 第 3、4 步的**函数体**我没逐行抓（只抓了签名行号），所以「`quantization_config` → 字符串」那一步的具体字段名
> （是 `quant_method` 还是 `quant_algo`）**未取到确切行**。要写死结论请引用 `get_quantization_config` 的入口签名 + 注册表，
> 不要臆造字段名。

## 6. 对 Task5 2.4 的可操作结论

1. **4090 D（SM89）上真正可跑且值得测的，只有 `fp8`（含 `w8a8_fp8`）与 `w8a8_int8` / `awq_marlin` / `gptq_marlin`**：
   `mxfp4`/`nvfp4` 系列要 Blackwell；`gguf` 是 CPU/llama.cpp 生态；`bitsandbytes` 依赖 bitsandbytes 包。
2. **裸 `gptq` 在 CUDA 上不存在**（`__init__.py:121-130`），只有 `gptq_marlin`；如果笔记里写 `--quantization gptq` 会直接
   `Invalid quantization method`。这是很容易写错的一个点。
3. `awq`/`gptq` 的 kernel 已 in-tree（`sglang/kernels/ops/quantization/`），
   **不是**老笔记里的 `from sgl_kernel import awq_dequantize` 单点——写引用时要用本 SHA 的路径。
4. 量化方法的**准入门槛是 `get_min_capability()`**（`base_config.py:189-198`，注释举例 70/75/80 = Volta/Turing/Ampere）；
   4090 D 是 SM89，所以 "需要 sm90/sm100" 的方法（如多数 FP4 路径）会在这里被挡掉。

## 7. 未取到 / 待补

| 点 | 状态 | 已尝试 |
|---|---|---|
| `awq/awq.py`、`gptq/gptq.py` 内容与 `sgl_kernel` import 行号 | **未取到** | `curl raw` 对旧路径 404、对新路径 HTTP 000（网络不通）；tree 路径已确认 |
| `w8a8_int8.py` 的核心类行号 | 已下载未 grep | 文件在 `src/python__sglang__srt__layers__quantization__w8a8_int8.py`（13178 B） |
| `QuantizationConfig.get_quant_method` 函数体 | 只取到签名行 275 | 需 `sed -n '275,310p' base_config.py` |
| `layers/quantization/kv_cache.py`（`BaseKVCacheMethod`） | 未抓 | 树里有该文件 |
