# 双镜像、NAS发布包与手动候选部署

本页提供构建、NAS 分发及隔离候选部署入口；自动调度见[回归 CI](ci.zh-CN.md)，共享切换见[环境提升](shared-promotion.zh-CN.md)。构建及部署操作应独立记录平台、提交和镜像身份。
CDM 使用 [OpenQA 样本](../ama-evaluation.md#openqa-regression)。新部署须使用匹配本次输入锁的工具注册。

## 发布形式与身份

按用户确定的精简方案，mini从指定**已提交SHA**构建，同仓库维护两个CPU镜像，通过NAS独立`releases`目录分发Docker镜像包。
不搭建registry，不推送GHCR；Spark读取发布包并`docker load`，无需从镜像仓库拉取这两个镜像。
现有DGX模型服务及其权重独立管理，不进入这条构建、部署或回退链。

| 身份 | 含义与校验 |
|---|---|
| `code_sha` | 导出源码的完整Git提交；不使用工作树修改冒充该提交 |
| `context_sha256` | `context-manifest.json`字节摘要，清单逐文件绑定源码与锁 |
| `base_image` | 固定Python基础镜像index digest，两个平台选择其对应平台manifest |
| `dependency_locks` | build / harness / tools三份实际依赖锁的SHA256；pip同时验证每个分发包hash |
| `image_id` | Docker实际镜像配置的`sha256:…`；build后与load后独立inspect，部署按此ID运行 |
| `archive_sha256` | `docker save`包的完整字节摘要，传输前后流式核验 |
| `release_sha256` | 发布清单字节摘要，从受控构建记录传给消费者；不能对同一未受信NAS文件重新hash后自称预期身份 |

**image ID、包SHA256和基础镜像index digest是不同的身份**。发布包没有registry manifest digest，不能把本地tag或image ID称为registry digest。
本地tag只方便构建，export按实际image ID执行；import与candidate都不信任tag，也不只信镜像包内的manifest。

`deploy/Dockerfile`有`harness`和`tools`两个target，两者都支持`linux/arm64`、`linux/amd64`。
tools安装已合并CDM适配器及远端协议所需依赖；harness另含PathVQA导入所需pyarrow，不给tools安装尚未合并的检索/视觉组件。
基础镜像固定为Python3.12 slim-bookworm；`deploy/locks/*.txt`固定直接与传递依赖版本和分发包hash，只安装binary wheel，不在部署端临时编译依赖。
版本锁约束依赖身份，不承诺不同构建机的镜像或tar字节一定相同；实际产物ID和hash逐次记录。

## 本地Python与构建

本地开发继续支持：

```sh
python -m pip install '.[remote-tools,pathvqa]'
ama tools init --config /private/tools-init.json
ama tools check --config /private/tools-server.json
ama tools serve --config /private/tools-server.json
```

本地Python模式没有容器的OS挂载隔离；需用独立账户或受限目录落实推理/评分权限。
部署CLI不读取`.env`、不调用模型。首次构建获取基础镜像和锁定依赖需要构建机的网络；代理按站点配置或单条命令注入，不修改全局代理。

```sh
# CODE_SHA必须是已审阅的完整提交；输出目录必须不存在。
ama deployment context --repo /work/ama --code-sha "$CODE_SHA" \
  --output /private/build-context
ama deployment build --context /private/build-context --output /private/image-release \
  --platform linux/arm64 --platform linux/amd64
```

`context`通过Git blob导出allowlist：Python源码、打包所需许可证/静态source锁、pyproject、Dockerfile和三份依赖锁。
不导出`.git`、`.env`、ama.json、local_data、数据集、数据库、病例、图像、运行记录或权重；仓库根`.dockerignore`另按默认拒绝限制上下文。
工作树脏文件和未跟踪文件不会进入该提交的context。`build`重查清单、额外文件与每个hash，漂移即停止。

build逐平台分别`buildx --load`并导出harness/tools，共四个tar。可只指定一个平台进行本地验证。
输出只有本地`build-state.json`、成功时的`release.json`以及镜像tar；失败只保留failed状态，不产出可发布的完整清单。
成功CLI返回`release_sha256`。构建日志、私有路径及认证信息保留在内网，token不放在构建参数、清单或镜像层中。

更新锁时显式审核版本变更，再提交；不在每次构建中重新解析：

```sh
uv pip compile --python-version 3.12 --generate-hashes --no-header --no-annotate \
  --output-file deploy/locks/build.txt deploy/locks/build.in
uv pip compile --python-version 3.12 --generate-hashes --no-header --no-annotate \
  --output-file deploy/locks/tools.txt pyproject.toml --extra remote-tools
uv pip compile --python-version 3.12 --generate-hashes --no-header --no-annotate \
  --output-file deploy/locks/harness.txt pyproject.toml --extra remote-tools --extra pathvqa
```

## 原子发布与Spark导入

NAS发布目录与NAS医学数据目录分开。真实路径放站点私有配置，发布端只写新release，不修改processed数据。

```sh
# mini：校验源与复制后的全部包；staging和目标在同一NAS目录/文件系统。
ama deployment publish --manifest /private/image-release/release.json \
  --manifest-sha256 "$RELEASE_SHA256" --releases-dir /nas/ama-releases \
  --release-id "sha-$CODE_SHA"

# Spark：只读NAS包；按本机CPU选择平台，先全量校验所选平台包，再load和inspect。
ama deployment import --manifest /nas/ama-releases/sha-CODE_SHA/release.json \
  --manifest-sha256 "$RELEASE_SHA256" --platform linux/arm64
```

publish只复制清单列出的tar和release.json，不复制build-state、源码工作区或任意旁边文件。
独占publish-lock拒绝并发同名发布；完成源/目标字节校验后一次目录rename暴露完整release，已有release拒绝覆盖。
发布文件设为0444，目录0755以兼容macOS/NAS原子rename；Spark使用只读NAS账户/挂载，不依赖文件mode替代站点ACL。
失败清理本次staging；进程被强杀留下的隐藏staging/lock由操作者核对无在途发布后清理，不自动删除已有release。
不适用同目录原子rename语义的存储应先报告阻塞，不能以未验证的跨文件系统copy替代。

import核对外部可信release SHA、协议、锁和平台，逐包核对完整SHA/大小；load后核对实际image ID、平台及code/role/context/base/依赖锁labels。
任何错误退出2，不报告imported，不部署候选。已load的缓存镜像可供排查，失败不自动删除其他任务的镜像。
手动清理发布物前先确认没有候选/回归/回退记录引用它；此入口不实现全局镜像prune或NAS垃圾回收。

## 隔离候选入口

基于[候选配置示例](../../deploy/candidate.example.json)在**工具主机**填写私有JSON。
指定release_manifest、受控release_sha256、code_sha、本机platform及已显式初始化的data_directory/registration_sha256。
不把token值写进JSON；配置只指定`token_env`，通过站点secret或进程环境注入对应token。

```sh
ama deployment plan --config /private/candidate.json --state-dir /private/candidate-state
# import已完成；deploy只使用本机已核验image ID，绝不pull或build。
ama deployment deploy --config /private/candidate.json --state-dir /private/candidate-state
ama deployment status --config /private/candidate.json --state-dir /private/candidate-state

# 显式运营探针；不调用模型，不生成医学验收分数。
python scripts/verify_candidate_deployment.py --config /private/candidate.json \
  --state-dir /private/candidate-state --episode-id REGISTERED_CASE_ID --restart

ama deployment stop --config /private/candidate.json --state-dir /private/candidate-state
```

plan离线验证配置、发布清单、实际登记数据库/工具schema，既不调用Docker也不联网。
deploy只创建`ama-candidate-*`项目，端口须18000以上且显式指定；拒绝已有项目/状态目录，端口冲突明确失败。
该端口规则不代替站点端口分配；Docker绑定失败不能改用已有共享端口。
状态目录与不可变数据目录不能重叠；项目、network、挂载和状态只属于该候选，不触共享工具或8000模型服务。

工具容器只读root、UID/GID10001、drop ALL capabilities、no-new-privileges，并限制CPU、memory、PIDs、会话容量与tmpfs大小。
只将`data.sqlite3`、`registration.json`和两份无token配置单文件ro挂载；不挂病例源、NAS根、targets/eval或Docker socket。
`/work`会话与`/tmp`使用独立tmpfs。启动只校验登记，不重建；缺登记、漂移、token缺失均不ready。
Docker进程Running只证明存活；healthcheck是容器内带鉴权的info/negative endpoint探针，deploy再从host按预期协议/SHA/data/schema核验。
只有二者通过才写`status=ready`，且`acceptance=not_run`，readiness范围明确为协议/身份探针。

私有manifest保存发布清单SHA、两个镜像ID及包hash、代码SHA、协议/工具schema、数据版本/锁、部署时间与生成配置hash。
server/readiness/compose文件漂移时status/stop拒绝使用它们；先恢复经记录的原文件，再执行stop。
验收与比较使用统一的不可变候选身份投影，绑定代码、配置、镜像、release、协议/schema、数据及生成文件hash，不包含健康检查时间戳。status把最新健康观察写入独立`health.json`，不改写已验收部署清单；promotion仍重新检查真实容器/登记健康，数据、镜像、schema或配置漂移仍拒绝提升。
未ready、异常、中断写失败状态；失败部署保留私有记录与显式stop入口，不静默回退旧共享版本。
SIGTERM走服务清理路径；stop grace默认35秒，HTTP读超时30秒，客户端连接/请求探针分别2/5秒，候选ready总等待默认90秒。
工具TTL默认600秒、max_sessions32；会话副作用请求不重试，超时依旧按阶段3的uncertain语义处理。
restart=unless-stopped用于候选进程故障；重启丢弃tmpfs会话，客户端需新建会话，不能继续旧session。

运营脚本验证两个会话使用相同call_id不冲突、删除一个不影响另一个、DELETE后旧session不可访问、重启清会话、临时区清空及数据库字节不变。
探针结果另写operational-smoke.json。使用合成登记时必须在审计中明确合成，不称真实cohort或视觉/检索能力已验收。
回退候选时先stop当前候选，再以**新candidate ID/状态目录**指向上一受控release SHA及匹配数据版本重新import/plan/deploy；核验后再让调用方显式选择。
本入口不改共享路由或模型端点；共享提升/回退属于阶段7。

## 单机Compose与mini/Spark分布式

[compose.yaml](../../deploy/compose.yaml)分别运行infer和score两个一次性容器。
`AMA_HARNESS_IMAGE`取import核验后的实际harness image ID，设置`AMA_PLATFORM`、唯一`AMA_RUN_PROJECT`、`AMA_MODEL`、`AMA_MODEL_CONFIG`、`AMA_INPUTS`、`AMA_ARTIFACTS`、`AMA_RUNS`。
推理只挂准备产物的dataset.json / episodes.jsonl / instructions.txt三个单文件，以及**受限NAS artifacts目录**；不挂整个dataset根。
CDM无图像时提供空的受控artifacts目录；不复制源数据。输出目录须允许UID10001写入，NAS输入与数据库须允许该UID只读，缺权限即阻塞。

```sh
# CXR / PathVQA当前没有远端工具，使用基础infer，不添加CDM override。
docker compose --env-file /private/run.env -f deploy/compose.yaml --profile infer run --rm infer

# CDM：明确指定已核验候选客户端；缺失/不匹配失败，不回退本地工具。
docker compose --env-file /private/run.env -f deploy/compose.yaml -f deploy/compose.cdm.yaml \
  --profile infer run --rm infer

# 评分账户另设置AMA_TARGETS、AMA_EVAL、AMA_RUN_ID，仅score获得这两个单文件。
docker compose --env-file /private/score.env -f deploy/compose.yaml --profile score run --rm score
```

score网络关闭、无模型/tool token；保持推理manifest中的`dataset_dir=/dataset`路径不变，原`ama eval`按标准协议读取独立targets/eval。
推理不挂targets，因此其子进程同样无该挂载；评分进程才能获得参考答案。真实运行时还需独立账户/runner权限配合，不能把同一主机管理员视作无权读取宿主机答案。
Compose 不编排回归预算与报告；标准 run → eval 见[执行评测](execution.zh-CN.md)，自动调用见[回归 CI](ci.zh-CN.md)。

单机工具候选默认bind127.0.0.1，仅host探针可达；**bridge容器不能据此默认访问该端口**。
若需同机infer访问，操作者显式选择受控私网绑定地址，或审核并接入候选独立network；客户端base_url使用实际可达地址并单独probe。
Linux上的host.docker.internal通过host-gateway映射，但不会把仅绑定loopback的服务变为私网可达。
mini/Spark模式同样显式绑定工具主机受控私网地址、放行候选端口，并从mini实际验证带鉴权probe；不默认开放0.0.0.0，不改模型网络配置。
NAS发布镜像包与NAS医学数据各自独立；mini只保留元数据、锁、配置/日志与镜像包，不复制sample/full大图像或raw。
