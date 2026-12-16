# StockPilot · 多仓库存分析工作台

查看各仓可用库存、锁定库存与补货缺口，按仓库或商品筛选，导出当前结果。

**v0.1.0** · [版本记录](CHANGELOG.md)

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

## 回归测试

```bash
.venv/bin/python -m pytest -q
```

测试使用临时数据库。演示仓库的库存、会话与运行日志均留在本机。
