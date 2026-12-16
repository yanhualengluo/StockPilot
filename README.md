# StockPilot · 企业级库存分析与智能调拨 Agent

从缺货排行发起调查，核查多仓库存与制度，生成调拨建议。人工审批通过后再发货，签收后核对两仓库存。

**v0.4.0** · [版本记录](CHANGELOG.md)

## 本机启动

使用 Linux、Python 3.12、uv 和 Node.js 22.12 以上版本。在项目根目录运行以下命令。

```bash
uv sync --frozen --extra local --python 3.12
(cd frontend && npm ci && npm run build)
.venv/bin/uvicorn stockpilot.api:app --host 127.0.0.1 --port 8098
```

打开[库存工作台](http://127.0.0.1:8098/)或[接口文档](http://127.0.0.1:8098/docs)。应用默认在 `.runtime/` 中启动独立的 PostgreSQL 和 Redis，首次运行按代码生成 5 个仓库、16 个 SKU 的模拟库存。请使用独立空库，本地演示仅绑定回环地址。

## 使用示例

- 点选缺货排行中的杭州仓无线蓝牙耳机，查看 SKU-1001 的库存明细。
- 可用库存等于在库量减去锁定量。缺货量等于安全库存扣除可用量和在途调入量，最低为零。
- 在总览输入「杭州仓 SKU-1001 的可用库存」，继续追问「那上海仓呢？」。初始库存下分别为 18 件、282 件。
- 通过 `LLM_URL` 和 `LLM_MODEL` 指定本机模型服务的 API 根地址及模型名。未配置时用指标模板。生成的 SQL 经过 SQLGlot 校验、只读角色、执行计划检查和超时限制，最多修正两次。
- 分别询问「2025 年调拨单上限是多少」和「2026 年调拨单上限是多少」，核对两版制度的 60 件与 100 件上限。
- 输入「给杭州仓 SKU-1001 生成调拨建议」。初始缺口为 102 件，上海仓扣除安全库存和缓冲后可调 152 件，现行单笔上限为 100 件。审核建议后发货，杭州仓先增加 100 件在途，签收后可用量从 18 件变成 118 件。

## 调拨如何执行

```mermaid
flowchart LR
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
- **一致性**　PostgreSQL 保存任务检查点和审批记录。发货时锁定两仓记录并重新校验版本，变更后须重新审批。Redis 承担会话缓存、限流、缺货排行和通知。重试同一请求时复用 `Idempotency-Key`。
- **身份**　默认使用单用户模拟环境。可配置独立的 `API_KEY` 和 `REVIEW_KEY`。对接签名令牌时设置 `OIDC_PUBLIC_KEY_FILE`、`OIDC_ISSUER`、`OIDC_AUDIENCE` 与 `TENANT_ID`，由 analyst 申请、reviewer 初审、supervisor 复核、receiver 签收。分级审批阈值由 `DUAL_APPROVAL_QTY` 配置。每个组织使用独立实例、数据库和 Redis 逻辑库。
- **独立账本**　可在本机单独运行 `.venv/bin/python -m scripts.wms_demo`。首次按演示库存建立模拟仓储账本。在启动应用的终端执行 `set -a && source .runtime/wms-client.env && set +a` 后再启动应用。仅用于本机联调。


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


## 回归测试

```bash
.venv/bin/python -m pytest -q
```

测试使用临时数据库。演示仓库的库存、会话与运行日志均留在本机。
