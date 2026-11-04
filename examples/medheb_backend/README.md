# MedSigLIP batch 与 MRI 编码示例

本目录把 DGX 上 2026-11-01 升级中可复用的计算部分整理为可审阅代码。
它不启动 HTTP/Qdrant、不扫描医院目录、不自动入库，也不改变 AMA 的工具接口。
部署中的数据清单、服务鉴权和断点续传 worker 仍由独立服务端项目管理。

## 两项升级及边界

| 项目 | 此处实现 | 不代表什么 |
|---|---|---|
| 大 batch | 一次前向编码 1/2/4/8/16 张图片，保持顺序；尾批重复最后一张，丢弃补齐行 | 不是 HTTP 多图上传，也不是启动多个 GPU 进程 |
| MRI | 一个 3D NIfTI 序列 → 最多 16 张切片 → 编码后平均聚合为一个 1152 维单位向量 | 不是原生 3D 模型、六序列融合、WSI 支持或已验证的临床提升 |

`encoder.py` 负责模型、batch 与数值协议；`mri.py` 负责体数据预处理及聚合。
AMA 的 `image_search_tools.py` 只做 HTTP 调用，不导入这些模块。

## 环境和运行

从仓库根目录运行。合成测试只需要 CPU，无需权重、API 密钥或医院数据：

```bash
python -m pip install -r examples/medheb_backend/requirements-test.txt
python -m pytest -q tests/test_medheb_backend.py
```

真实编码另需适配机器架构的 CUDA PyTorch、支持 `SiglipVisionModel` 的 Transformers
及本地 `google/medsiglip-448` 权重。已部署 DGX 环境使用 ARM64、PyTorch 2.11/CUDA 13；
此示例不提供跨硬件通用的基础镜像。先确认容器能够访问 GPU，并设置有限的
cgroup-v2 内存上限（不超过 16 GiB）。NAS 和权重只读挂载，输出写本地 SSD。
checkpoint 的 revision 应与可信下载清单一致；传入 revision 不会校验权重文件。

以下代码在容器内执行，路径由挂载决定；它创建一个新的本地输出目录：

```python
import json
from pathlib import Path
import numpy as np
from examples.medheb_backend.encoder import GPUEncoder, encode_batches

paths = sorted(Path("/images").glob("*.jpg"))
if not paths:
    raise RuntimeError("没有找到输入图片")
out = Path("local_data/medheb-encoding/b16")
out.mkdir(parents=True, exist_ok=False)
encoder = GPUEncoder("/models/medsiglip", batch_size=16)
(out / "signature.json").write_text(encoder.signature)
for i, vectors in enumerate(encode_batches(encoder, paths)):
    np.save(out / f"batch-{i:06d}.npy", vectors, allow_pickle=False)
# 全部成功后才发布行映射；各数组按 paths 顺序拼接。
(out / "completed.json").write_text(json.dumps({"inputs": [str(p) for p in paths]}))
```

这个最小示例没有断点续传：失败目录不能视为完成，重试使用新目录。
生产 worker 应保留向量缓存、确定性 point ID 和 Qdrant 确认后提交进度的逻辑。
batch、模型版本或预处理改变时使用独立缓存/集合；查询必须匹配入库签名。
即使维数相同，也不能混查切片向量、体数据向量和不同编码协议。

MRI 在同一个常驻 encoder 上调用：

```python
from examples.medheb_backend.mri import encode_volume

vector, metadata = encode_volume(encoder, "/volumes/example.nii.gz")
assert vector.shape == (1152,)
# 持久化时同时保存 metadata["signature"]、源文件哈希、来源与序列。
# 此函数不自动推断患者身份、序列、数据划分，也不写数据库。
```

可以顺序提交多个图片 batch，无需重复加载模型。MRI 示例在每个体数据内部对切片组 batch，
没有跨体数据混合调度；batch=16 表示 16 张切片，不是同时加载 16 个 MRI。

## MRI 算法及故障处理

1. 读取原始 3D NIfTI，检查空间变换、尺寸、有限体素和非空区域。
2. nibabel 做 RAS 轴重排；保留斜位，不做斜位重采样或配准。
3. 非零体素 1%/99% 分位数归一化；沿重排后第三轴均匀选最多 16 张非空切片。
4. 保持物理面内纵横比，缩放并补黑边至 448×448 RGB，再经过 checkpoint 处理器。
5. MedSigLIP 输出切片单位向量；FP32 等权平均再 L2 归一化为序列体数据向量。

假设是“切片特征平均可作为体数据的初步检索表示”，尚无临床质量验证。
不使用 ROI、mask 或诊断标签。患者映射和数据划分未验证前，医院影像仅用于内部探索，
不能混入 AMA 正式评测参考库。

4D、缺少空间变换、空/恒定影像、非有限体素、过大体数据或无效向量会明确报错。
512 MiB 限制仅针对 float32 体素数组；mask、分位数计算及缓存需要额外内存。
GPU 不可用或模型不完整时不回退 CPU；OOM 不会自动减小 batch 后混用原签名。
容器上限及 PyTorch 分配器上限不能保证共享机器绝不 OOM。

## 已有结果与本 PR 的验证范围

以下为 **2026-11-01 DGX 部署版本**的受控记录，不是本目录当前提交的重新 GPU 测速：
同一组 96 张图片，每档三轮取中位数。

| batch | 纯 GPU 编码（张/秒） | 读取、预处理、编码、确认写入（张/秒） |
|---|---:|---:|
| 2 | 45.28 | 14.43 |
| 4 | 45.62 | 14.45 |
| 8 | 41.15 | 13.60 |
| 16 | 41.99 | 12.66 |

完整流水线为本次串行实验，不是生产预取 worker 的全库吞吐；共享 GPU、热缓存和小样本限制保留。
因此默认保留 batch=2，不能宣称 batch=16 提速。不同 batch 存在微小数值差异。
证据在 DGX 服务项目 `upgrades/batch-mri-20261101/state/benchmark/summary.json`；
正式启动脚本另以 batch=16、limit=32 完成缓存和 Qdrant 确认写入。

MRI 部署原型使用两个来源各 6 个命名病例组、每组六序列，共 72 个体数据；
12 组真实 HTTP 查询、4 项异常检查通过。这验证工程行为，不验证临床质量。
batch=2/16 最大元素差约 0.000299，样本内同来源同序列 Top-3 排序一致。
证据为同目录的 `mri-live-validation.json` 和 `mri-batch-comparison.json`；
私有结果、病例映射和影像不提交 Git。

本 PR 的 CPU 合成测试覆盖分块顺序、尾批补齐、协议隔离、MRI 方向与尺寸、
错误输入、体素内存边界及向量聚合。mock encoder 测试不是 CUDA 性能或模型质量证据。
整理时另与部署源码快照比较：4 个合成体数据（含轴翻转、短体数据及斜位）的 PNG 字节和
几何元数据一致，聚合结果与五档 batch 签名一致；这仍不是 GPU 前向一致性验证。
部署采用重构代码前，仍须在独立集合进行实际 checkpoint 的数值一致性验证。

## 与现有服务的关系

- 原二维 API：8766，GPU 编码查询图，Qdrant 检索并返回来源报告/标签；AMA 仍接这个接口。
- MRI 实验 API：独立容器、回环 8767，仅接受预备清单中的 `query_id`，未接入 AMA。
- GPU 编码与 Qdrant 存储/检索是不同环节；GPU 编码不等于 Qdrant 查询运行在 GPU。

部署中的 MRI 接口以 `X-API-Key` 鉴权。`GET /queries` 列出匿名 query ID；
`POST /search/mri` 请求示例：

```json
{"query_id":"由 /queries 获取的 ID","dataset":"ICC","top_k":3}
```

`dataset` 可为 ICC/HCC 或省略，始终搜索同一序列。返回候选体数据、分数，附带
`scope=internal_exploration_not_eval_safe`、`case_group_excluded=true`、
`patient_identity_verified=false`，不生成报告。同病例键/文件排除不等于已验证的跨来源患者排除。
部署、全量审计及 HTTP 实现未打包在本目录，不能仅凭此示例启动服务。
