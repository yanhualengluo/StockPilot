# StockPilot · 多仓库存分析工作台

用自然语言查看库存与缺货排行，核对执行的 SQL，沿用上下文切换仓库或商品。

**v0.2.0** · [版本记录](CHANGELOG.md)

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

## 回归测试

```bash
.venv/bin/python -m pytest -q
```

测试使用临时数据库。演示仓库的库存、会话与运行日志均留在本机。
