# MedGemma MRI 计算示例

仿照 `examples/medheb_backend/`，这里只保留可复用、可测试的计算代码，
不提供 HTTP 服务或 Docker 部署。AMA 适配器不导入这些模块，核心安装无需
PyTorch、Transformers、nibabel 或 NumPy。

数据流：受控 manifest → `Engine.read` → `prepare` → 本地模型 → Observation。
清单格式：

```json
{"case001":{"T2":{"path":"case001/t2.nii.gz","sha256":"<64 hex characters>"}}}
```

`prepare` 检查路径 containment、摘要、256 MiB 文件上限和 3200 万体素上限；
仅接受 3D NIfTI。进行 RAS 轴重排、全体素 1%/99% 分位数归一化，
沿第三轴均匀选最多 32 张切片，默认 16 张，保留端点。斜位不重采样。
坐标为 voxel (0,0,index) 的 RAS 毫米位置，不是切片中心。
只看采样切片，不宣称读取完整体数据。

`TransformersBackend.answer` 将切片图像和编号交替输入，再附上问题，
仅解码新生成 token。权重从本地离线加载，采用 bfloat16 和 CUDA；需要
与目标机器匹配的 PyTorch、Transformers、accelerate。模型版本由操作员传入
40 位上游提交号；该参数本身不证明本地权重与 revision 一致，必须另行核验。

本地上下文策略上限 32768 token（包括最多 512 个生成 token），同时遵守模型
配置上限；超过时拒绝，不静默截断。生成 max_time=120 是协作式停止，
不是硬性 CUDA 中断。独立服务必须在推理实际结束前保持并发锁。

官方依据：
- https://huggingface.co/google/medgemma-1.5-4b-it
- https://github.com/google-health/medgemma/blob/main/notebooks/high_dimensional_ct_hugging_face.ipynb

官方 CT 示例采用有序图像、切片编号和最多 85 张均匀采样切片。
MRI 百分位归一化是本示例的设计假设，不是官方已验证 MRI 方案；未套用 CT HU 窗宽。
1152 维检索向量不会输入 MedGemma。未验证临床效果或真实推理性能。

路径越界、摘要不一致、形状超限、非有限值、恒定影像、上下文超限或响应
schema 不合法会报错；GPU OOM 不自动降级或静默减少切片。
NAS/权重应只读，派生数据与缓存写独立本地 SSD，不纳入 Git。

```sh
python -m pip install -r examples/medgemma_backend/requirements-test.txt
PYTHONPATH=src python -m pytest tests/test_medgemma_mri.py -q
```
