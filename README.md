# StockPilot · 家具售后与质量分析

[售后工作台](http://127.0.0.1:8098/)按订单版本核对配件、分包和历史补发，审批后分配库存。发货和签收支持人工登记或通过 `POST /api/care/logistics` 接收物流事件。[质量分析](http://127.0.0.1:8098/#care-analysis)可查询「近 30 天各仓库缺件投诉率」，追问「按型号呢」，查看口径、SQL 和关联工单。支持日趋势、周趋势、上个自然月、升降幅排序以及总成本与平均成本。点击「调查缺件投诉」可按当前时段和选中的分组核对两期投诉率。投诉率上升时，模型根据上一步结果选择只读工具，最多五步。调查分别展示分组与原查询范围的剩余涨幅，无模型时使用规则。

在「智能排查」选择 SO-1001-1，输入「柜门不齐，合页是不是发错了？」可核对手册版本、页码和原文。输入「两根挂衣杆一样长，是发错了吗？」后可补充实测长度。系统按本单装箱清单核对规格，按需查手册和对应包裹，规格冲突转人工。改问「缺一根挂衣杆」，再补充「右侧的」可转缺件工单。在 SO-1002-1 输入「只收到 A 箱，挂衣杆没收到，可能漏发了吗？」后可插问物流。关闭页面后从「我的到货跟进」恢复，B 箱签收后需回访实收情况。确认仍缺件时重新核验配件、签收、补发和库存。对话按客服和订单商品隔离，保留最近六轮展示记录，清空会删除该会话的检查点。诊断只读业务数据，补发需要另行确认和审批。

配置 `LLM_URL`、`CARE_MODEL` 后，由模型在 LangGraph 上选择只读工具和可引用片段。默认使用 BM25，未配置模型时按规则排查。可通过 `CARE_RETRIEVAL=hybrid` 配合 rag 依赖、本地 BGE-M3、Milvus 和 BGE 重排模型启用混合检索。运行 `.venv/bin/python evals/care_diagnosis.py --out diagnosis.json` 可复测[三组对照](results/care/diagnosis_v16.json)，需本地推理服务和两套检索环境。运行 `.venv/bin/python evals/care_journeys.py --out journeys.json` 验证四条模拟流程，配置本地 `LLM_URL` 后追加 `--model` 可复核[模型调用和业务状态](results/care/journeys_v19.json)。题目、手册与订单均为演示样例。

有权使用的 PDF 可用 `uv run --no-sync --with 'pypdfium2>=5,<6' --with 'Pillow>=11' python scripts/read_manual.py guide.pdf --model WD-01 --edition V2 --source 安装手册` 转为分段草稿。校对后移除 `review_required`，通过下方导入接口提交 `guides`。可指定 `CARE_VISION_MODEL` 为本机 Qwen2.5-VL 权重目录，`ML_PYTHON` 指向安装 PyTorch、Transformers 4.57、Pillow 和 torchvision 的环境。此时脚本支持 `--vision`，客服界面也可识别照片。原图不存入对话，核实并加入描述的文字会随对话保存。

外部数据库默认不生成售后样例，通过 `POST /api/care/intake` 导入商品、装箱清单、初始库存、政策和订单。首次使用空库演示可设置 `CARE_DEMO=1`。系统先核对应发配件的编号、名称和规格。装箱清单可选填 `spec` 中的长度 `length_mm`、方位 `side`、柜格 `compartment` 和螺纹 `thread`。剩余候选超过 6 件时才用 BM25 缩小范围。配置支持 `structured_outputs.choice` 的本地 vLLM 后，模型可在候选编号中选择或放弃。

将 `CARE_OLIST_DIR` 指向 Olist 的原始 CSV 目录，首次启动后可在[历史回放](http://127.0.0.1:8098/#care-history)核对配送时间。历史订单只读，不参与售后统计。已准备 vLLM 和本地 Qwen3-4B 权重时，可用 `./scripts/start.sh --care` 启动模型辅助识别，候选配件需要人工确认。

运行 `.venv/bin/python evals/care_replay.py --data "$CARE_OLIST_DIR" --out replay.json` 可在隔离库回放家具订单。设置本机 `LLM_URL` 并追加 `--bedroom-model` 可验证卧室家具工单。分箱、客户描述、人工核实、库存和物流回调均为仿真。配件识别和售后动作策略对照的入口分别为 `evals/care_language.py` 和 `training/care_grpo.py`。

在[示例工单 CS-102](http://127.0.0.1:8098/#care/CS-102)点击「查看建议」默认显示 GRPO 建议，点击「对照规则」可手动核查。RL 支持衣柜、柜体和书桌累计申报 1 至 2 件，其他情况可点「按规则核查」。策略异常或冲突时转人工。补发仍需人工审批，提交和批准时重新校验。无本地推理缓存时使用导出动作表。训练后运行 `python training/export_care_policy.py --checkpoint .runtime/care-grpo-run/grpo_56.pt` 可同时生成动作表和本地推理缓存，重启后生效。

原[库存调拨](http://127.0.0.1:8098/#home)与训练实验保留独立入口。

- **库存查询**　FastAPI 接收请求，后端解析仓库、商品和指标，校验 SQL 后在 PostgreSQL 中执行只读查询。
- **调拨流程**　LangGraph 并行查询库存和制度，再根据安全库存、在途数量和单笔限额计算方案。审批时重新检查库存版本。
- **模型训练**　支持 Qwen3 LoRA 微调、规划器监督训练、终局 GRPO 和分阶段训练。

**v1.9.0** · [版本记录](CHANGELOG.md)

## 快速启动

使用 Linux、Python 3.12、uv 和 Node.js 22.12 以上版本。在项目根目录运行以下命令。

```bash
uv sync --frozen --extra local --python 3.12
(cd frontend && npm ci && npm run build)
.venv/bin/uvicorn stockpilot.api:app --host 127.0.0.1 --port 8098
```

打开[售后工作台](http://127.0.0.1:8098/)或[接口文档](http://127.0.0.1:8098/docs)。应用默认在 `.runtime/` 中启动独立的 PostgreSQL 和 Redis，首次运行按代码生成 5 个仓库、16 个 SKU 的模拟库存。请使用独立空库，服务默认绑定本机回环地址。

## 限时补货

在「调拨中心 → 限时补货试算」选择商品和调入仓，填写从现在到入库的总小时数（含审批、备货、运输）。按期到货量只计入时效已知且能在期限内入库的货物。调入仓填全部在途货物的最晚到货小时数，未确认按期的在途会占用账面缺口，需单独核实。

也可以下载 CSV 模板，替换示例行后试算自己的库存。每次一个 SKU、一个调入仓，文件发送到工作台后端计算，不写库存、不创建申请。示例模板在 24 小时内可从广州调 50 件、北京调 47 件，还缺 5 件。可导出试算单。使用工作台库存时，可生成首笔调拨建议，审批前请复核时效，每笔发货后按最新库存重新试算。

## 库存调拨示例

- 在库存明细里筛选杭州仓、搜索 SKU-1001。点击缺货排行中的无线蓝牙耳机，可以直接发起调拨调查。
- 可用库存等于在库量减去锁定量。缺货量等于安全库存扣除可用量和在途调入量，最低为零。
- 在总览输入「杭州仓 SKU-1001 的可用库存」，继续追问「那上海仓呢？」。初始库存下分别为 18 件、282 件。
- 通过 `LLM_URL` 和 `LLM_MODEL` 指定本机模型服务的 API 根地址及模型名。未配置时用指标模板。生成的 SQL 经过 SQLGlot 校验、只读角色、执行计划检查和超时限制，最多修正两次。
- 分别询问「2025 年调拨单上限是多少」和「2026 年调拨单上限是多少」，核对两版制度的 60 件与 100 件上限。
- 输入「给杭州仓 SKU-1001 生成调拨建议」。初始缺口为 102 件，上海仓扣除安全库存和缓冲后可调 152 件，现行单笔上限为 100 件。审核建议后发货，杭州仓先增加 100 件在途，签收后可用量从 18 件变成 118 件。

## 调拨流程

```mermaid
flowchart TD
  A[提出调拨需求] --> B{仓库和商品是否齐全}
  B -- 缺少信息 --> C[请用户补充] --> B
  B -- 齐全 --> D[核对库存与在途]
  B -- 齐全 --> E[检索现行制度与补查条款]
  D --> F[选择调出仓并复核数量]
  E --> F
  F --> G[人工审批]
  G -- 库存版本变化 --> B
  G -- 审批通过 --> H[扣减调出仓并登记在途]
  H --> I[签收与对账]
```

- **调查**　LangGraph 并行调度库存和制度调查，供给角色选择调出仓，风控角色根据安全库存、在途、调拨上限和证据完整性复核。缺失必要条款时暂停制单。
- **权限**　MCP 仅提供库存聚合、快照、制度检索和调拨状态查询。用 `MCP_SIDECAR=1` 启动独立工具进程。审批、发货和签收走 FastAPI 的授权接口。服务通过 `POST /api/ask/stream` 返回执行事件。
- **一致性**　PostgreSQL 保存任务检查点和审批记录。发货时锁定两仓记录并重新校验版本，变更后须重新审批。Redis 承担会话缓存、限流、缺货排行和通知。POST 请求按已验证的用户和接口限流，共享密钥或匿名模式按 IP 限流。令牌桶容量 60，每秒补 1 个。重试同一请求时复用 `Idempotency-Key`。
- **身份**　默认使用本机单用户模式。可配置独立的 `API_KEY` 和 `REVIEW_KEY`。对接签名令牌时设置 `OIDC_PUBLIC_KEY_FILE`、`OIDC_ISSUER`、`OIDC_AUDIENCE` 与 `TENANT_ID`，由 analyst 申请、reviewer 初审、supervisor 复核、receiver 签收。分级审批阈值由 `DUAL_APPROVAL_QTY` 配置。每个组织使用独立实例、数据库和 Redis 逻辑库。
- **独立账本**　可在本机单独运行 `.venv/bin/python -m scripts.wms_demo`。首次启动时使用初始库存建立独立的模拟仓储账本。在启动应用的终端执行 `set -a && source .runtime/wms-client.env && set +a` 后再启动应用。仅用于本机联调。


## 制度检索

默认以 BM25 在生效版本中匹配条款。混合检索将 BGE-M3 的向量召回与关键词召回按 RRF 融合，再用 BGE-Reranker 对候选条款重排。下面的可选步骤会下载模型，并在独立的 Python 环境加载权重。

```bash
uv sync --frozen --extra local --extra rag
uv venv .ml --python 3.12
uv pip install --python .ml/bin/python torch==2.9.1 transformers==4.57.1 sentencepiece==0.2.2
.venv/bin/python scripts/models.py
RETRIEVAL=hybrid .venv/bin/uvicorn stockpilot.api:app --host 127.0.0.1 --port 8098
```

默认在单进程下使用 Milvus Lite。如果使用独立服务，先运行 `docker compose -f ops/compose.milvus.yaml up -d`，再为应用进程设置 `MILVUS_URI=http://127.0.0.1:19537`。模型、索引和事件记录均不随源码发布。


## Docker 部署

将 `.env.example` 复制为 `.env`，分别填入随机的 `PG_PASSWORD`、`API_KEY` 和 `REVIEW_KEY`，建议使用十六进制字符串。执行 `docker compose up --build -d` 启动 Web、PostgreSQL 和 Redis，访问本机 8098 端口。与本机进程同时运行时请调整 `PORT`。模型服务和向量服务需要容器可达的地址。

## 微调与本地推理

使用独立 GPU 环境。按本机 CUDA 版本选择合适的 PyTorch 和 vLLM。先准备 Qwen3-4B-Instruct-2507 的 BF16 权重与分词器，放入 `.runtime/qwen-base/`。训练和部署使用相同底模。运行测试或训练时请勿设置指向业务库的连接变量。

```bash
# 没有建立 .ml 时先执行 uv venv .ml --python 3.12
uv pip install --python .ml/bin/python torch==2.9.1 transformers==4.57.1 peft==0.17.1 accelerate==1.10.1 vllm==0.14.1 sentencepiece==0.2.2
.venv/bin/python training/build.py
CUDA_VISIBLE_DEVICES=0 .ml/bin/python training/fit.py
GPU_ID=0 MODEL_PORT=18769 ./scripts/start.sh --full
```

训练脚本根据模拟的库存口径、制度问法和工具定义生成指令样本，在 PostgreSQL 中执行参考 SQL。LoRA 训练只对回答部分计算损失。启动脚本加载底模 `qwen-base` 与已有适配器 `stockpilot`。连接已启动的推理服务可执行 `LLM_URL=http://127.0.0.1:18769/v1 LLM_MODEL=stockpilot ./scripts/start.sh`。

## Agentic RL 后训练

[数据合成](src/stockpilot/synthesis)生成库存和调拨任务。[策略模块](src/stockpilot/rl)负责环境交互、动作校验和奖励计算。[训练脚本](training)支持规划器 SFT、终局 GRPO 和分阶段训练。

GPU 环境依赖见 [requirements-rl.txt](training/requirements-rl.txt)。准备底模、父适配器和训练数据后，可运行 `bash scripts/train_local.sh --help` 查看参数。实验配置和结果见[评测记录](results/)。

## 追踪和评测

- 可选的本机观测环境需要 Docker。首次启动会下载并校验 ELK 组件。分别在独立终端启动 `scripts/langfuse.sh` 和 `scripts/elk.sh`，再以 `OBSERVABILITY=1` 启动应用。凭据由脚本随机生成并保存在本机。通过任务详情的追踪 ID 核对模型、工具和制度条款。
- `./scripts/check_browser.sh` 在已构建的前端上执行 Playwright 测试。首次运行会安装 Chromium，系统需要满足浏览器运行依赖。
- `evals/holdout.json` 是固定的模拟业务测试题，`evals/shift.json` 用于更换库存和问法后的复测。生成训练样本、准备检索模型并启动双模型推理服务后，可执行下列回归测试。

```bash
export LLM_URL=http://127.0.0.1:18769/v1
TASKS_ONLY=1 .venv/bin/python evals/run.py
.venv/bin/python evals/shift.py
```

完整评测另需独立的评审模型。将 `JUDGE_MODEL` 指向本机 Qwen3-8B-FP8，在空闲显卡上运行 `scripts/judge.sh`，再执行 `JUDGE_URL=http://127.0.0.1:18768/v1 .venv/bin/python evals/run.py`。评测脚本记录工具及参数完全匹配率、查询结果正确率、制度召回、请求延迟和吞吐。模型评分与库存约束的独立复算分别保存，分歧需人工复核。

`tests/stack_flow.py` 是可选的全服务联调。需要上述两个本机推理服务、独立 Milvus、Langfuse 和 ELK。它在初审后重启应用和工具进程，复核签收、重复请求及独立仓储账本。默认单元测试无需这些服务。


## 回归测试

```bash
uv sync --frozen --extra local --extra synthesis --python 3.12
.venv/bin/python -m pytest -q
```

测试使用临时数据库。工作台的库存、会话与运行日志保存在本机。
