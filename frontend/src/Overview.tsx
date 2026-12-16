import { useState, useRef, useEffect } from 'react'
import {
  Warehouse,
  PackageOpen,
  ArrowRight,
  Download,
  Search,
  Boxes,
  Truck,
  AlertTriangle,
  Box,
  ChevronLeft,
  ChevronRight,
  SlidersHorizontal,
  ArrowUpRight,
  Sparkles,
} from 'lucide-react'
import * as ec from 'echarts/core'
import { BarChart } from 'echarts/charts'
import { TooltipComponent, GridComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import { type Workspace, type Stock, sum, fmt, exportCSV } from './model'
ec.use([BarChart, GridComponent, TooltipComponent, CanvasRenderer])
function Chart({ stock, filter }: { stock: Stock[]; filter: (s: string) => void }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const chart = ec.init(ref.current!)
    const wh = Array.from(new Set(stock.map((s) => s.wh))).sort()
    const group = wh.map((w) => stock.filter((s) => s.wh === w))
    const colors = ['#17886e', '#a2dcca', '#ffb15e']
    chart.setOption({
      animationDuration: 320,
      grid: { top: 12, left: 9, bottom: 4, right: 10, containLabel: true },
      color: colors,
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow', shadowStyle: { color: '#f5f9f8' } } },
      xAxis: {
        type: 'category',
        data: group.map((g) => g[0].warehouse),
        axisLabel: { color: '#576960', margin: 13 },
        axisLine: { show: false },
        axisTick: { show: false },
      },
      yAxis: {
        type: 'value',
        axisLabel: { color: '#85938e' },
        splitLine: { lineStyle: { type: 'dashed', color: '#e8eeeb' } },
      },
      series: (['available', 'reserved', 'incoming'] as const).map((key, i) => ({
        type: 'bar',
        name: ['可用', '锁定', '在途'][i],
        barMaxWidth: 51,
        stack: 'total',
        data: group.map((g) => sum(g, key)),
        itemStyle: { borderRadius: i === 1 ? [5, 5, 0, 0] : 0 },
      })),
    })
    chart.on('click', (e) => filter(wh[e.dataIndex]))
    const observer = new ResizeObserver(() => chart.resize())
    observer.observe(ref.current!)
    return () => {
      observer.disconnect()
      chart.dispose()
    }
  }, [stock, filter])
  return <div ref={ref} style={{ height: 209 }} role="img" aria-label="各仓可用、锁定、在途分布" />
}
const state = (r: Stock) =>
  r.shortage
    ? '待补货'
    : r.available < r.safety
      ? '在途覆盖'
      : r.available >= r.safety * 2
        ? '库存充足'
        : '正常'
const tone: Record<string, string> = { 待补货: 'warning', 正常: 'ok', 库存充足: 'teal', 在途覆盖: 'blue' }
type Props = { data: Workspace; plan: (r: Stock) => void; ask: (q: string) => void; detail?: boolean }
export function Dashboard({ data, plan, ask, detail }: Props) {
  const [wh, setWh] = useState(''),
    [search, setSearch] = useState(''),
    [status, setStatus] = useState(''),
    [category, setCategory] = useState(''),
    [page, setPage] = useState(0)
  const [question, setQuestion] = useState('')
  const all = data.stock
  const subset = all.filter((r) => (!wh || r.wh === wh) && (!category || r.category === category))
  const rows = subset.filter(
    (r) =>
      (!status || state(r) === status) &&
      (r.product + r.sku + r.warehouse).toLowerCase().includes(search.toLowerCase()),
  )
  useEffect(() => setPage(0), [wh, category, search, status])
  const size = detail ? 12 : 6
  const max = Math.max(1, Math.ceil(rows.length / size))
  const current = Math.min(page, max - 1)
  const shortage = subset.filter((x) => x.shortage)
  const available = sum(subset, 'available'),
    total = sum(subset, 'on_hand')
  const stats = [
    {
      label: '在库总量',
      value: total,
      info:
        new Set(subset.map((r) => r.sku)).size +
        ' 个 SKU · ' +
        new Set(subset.map((r) => r.wh)).size +
        ' 个仓库',
      icon: Boxes,
      tone: 'teal',
    },
    {
      label: '可用库存',
      value: available,
      info: '锁定 ' + fmt(sum(subset, 'reserved')) + ' 件',
      icon: PackageOpen,
      tone: 'blue',
    },
    {
      label: '缺货总量',
      value: sum(subset, 'shortage'),
      info: shortage.length + ' 条仓库商品记录需补货',
      icon: AlertTriangle,
      tone: 'warning',
    },
    {
      label: '在途库存',
      value: sum(subset, 'incoming'),
      info:
        data.orders.filter(
          (o) => o.status === 'in_transit' && subset.some((r) => r.wh === o.target && r.sku === o.sku),
        ).length + ' 单待签收',
      icon: Truck,
      tone: 'violet',
    },
  ]
  const ranked =
    wh || category
      ? shortage
      : data.rank.map((key) => all.find((r) => r.wh + ':' + r.sku === key)!).filter((r) => r && r.shortage)
  const download = () =>
    exportCSV('StockPilot-库存明细', [
      ['商品', 'SKU', '仓库', '在库', '可用', '锁定', '在途', '安全库存', '缺口'],
      ...rows.map((r) => [
        r.product,
        r.sku,
        r.warehouse,
        r.on_hand,
        r.available,
        r.reserved,
        r.incoming,
        r.safety,
        r.shortage,
      ]),
    ])
  return (
    <>
      <div className="head">
        <div>
          <h1>{detail ? '库存明细' : '库存总览'}</h1>
          <p>
            {detail ? '按仓库和 SKU 核对库存组成与补货缺口' : '查看各仓库存与缺口，优先处理需要补货的商品'}
          </p>
        </div>
        <div className="row controls">
          <label className="select">
            <Warehouse />
            <select aria-label="仓库" value={wh} onChange={(e) => setWh(e.target.value)}>
              <option value="">全部仓库</option>
              {Object.entries(data.warehouses).map(([v, n]) => (
                <option key={v} value={v}>
                  {n}
                </option>
              ))}
            </select>
          </label>
          <button onClick={download}>
            <Download />
            导出 CSV
          </button>
        </div>
      </div>
      {!detail && (
        <>
          <form
            className="overview-prompt"
            onSubmit={(e) => {
              e.preventDefault()
              if (question.trim()) ask(question.trim())
            }}
          >
            <Sparkles />
            <input
              value={question}
              maxLength={300}
              aria-label="向库存助手提问"
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="向库存助手提问，例如「杭州仓哪些商品缺口最大？」"
            />
            <button
              type="button"
              onClick={() => ask(wh ? data.warehouses[wh] + '哪些商品缺口最大？' : '哪些商品缺货量最大？')}
            >
              查缺口
            </button>
            <button type="button" onClick={() => ask('单次调拨上限是多少？')}>
              查制度
            </button>
            <button type="submit" disabled={!question.trim()} className="primary" aria-label="提交问题">
              <ArrowRight />
            </button>
          </form>
          <div className="stats">
            {stats.map((s) => (
              <article className="panel stat" key={s.label}>
                <div className="row">
                  <span className={'ico ' + s.tone}>
                    <s.icon />
                  </span>
                  {s.label}
                </div>
                <strong>
                  {fmt(s.value)}
                  <small>件</small>
                </strong>
                <span className="muted">{s.info}</span>
              </article>
            ))}
          </div>
          <div className="charts">
            <section className="panel">
              <div className="split">
                <h2>各仓库存分布</h2>
                <button className="link" onClick={() => ask('按仓库统计可用库存')}>
                  问问助手 <ArrowUpRight />
                </button>
              </div>
              <div className="legend">
                <i />
                可用
                <i />
                锁定
                <i />
                在途<small>单位 · 件</small>
              </div>
              <Chart stock={all} filter={setWh} />
            </section>
            <section className="panel">
              <div className="split">
                <h2>缺货排行</h2>
                <span className="muted">按缺口 · 件</span>
              </div>
              <div className="ranks">
                {ranked.slice(0, 5).map((r, i) => (
                  <button
                    key={r.sku + r.wh}
                    onClick={() => plan(r)}
                    title={'为' + r.warehouse + '生成调拨建议'}
                  >
                    <b>{i + 1}</b>
                    <span>
                      {r.product}
                      <small>{r.warehouse}</small>
                    </span>
                    <div>
                      <i style={{ width: (100 * r.shortage) / ranked[0].shortage + '%' }} />
                    </div>
                    <strong>{r.shortage}</strong>
                    <ChevronRight />
                  </button>
                ))}
                {!ranked.length && <p>该范围暂无缺口</p>}
              </div>
            </section>
          </div>
        </>
      )}
      <section className="panel table-panel">
        <div className="split wrap">
          <h2>
            {detail ? '仓库商品记录' : '库存明细'} <small>{rows.length} 条</small>
          </h2>
          <div className="row controls">
            <label className="search">
              <Search />
              <input
                aria-label="搜索库存"
                type="search"
                placeholder="搜索商品或 SKU"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </label>
            {detail && (
              <label className="select">
                <select aria-label="品类" value={category} onChange={(e) => setCategory(e.target.value)}>
                  <option value="">全部品类</option>
                  {Array.from(new Set(all.map((r) => r.category))).map((n) => (
                    <option key={n}>{n}</option>
                  ))}
                </select>
              </label>
            )}
            <label className="select">
              <SlidersHorizontal />
              <select aria-label="库存状态" value={status} onChange={(e) => setStatus(e.target.value)}>
                <option value="">全部状态</option>
                {Object.keys(tone).map((n) => (
                  <option key={n}>{n}</option>
                ))}
              </select>
            </label>
          </div>
        </div>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>商品 / SKU</th>
                <th>仓库</th>
                <th>在库</th>
                <th>可用</th>
                <th>锁定</th>
                <th>在途</th>
                <th>安全库存</th>
                <th>缺口</th>
                <th>状态</th>
                <th>操作</th>
              </tr>
            </thead>
            <tbody>
              {rows.slice(size * current, size * (current + 1)).map((r) => (
                <tr key={r.wh + r.sku}>
                  <td>
                    <div className="row">
                      <span className="ico faint">
                        <Box />
                      </span>
                      <b>
                        {r.product}
                        <small>{r.sku}</small>
                      </b>
                    </div>
                  </td>
                  <td>{r.warehouse}</td>
                  <td>{r.on_hand}</td>
                  <td>{r.available}</td>
                  <td>{r.reserved}</td>
                  <td>{r.incoming}</td>
                  <td>{r.safety}</td>
                  <td className={r.shortage ? 'orange' : ''}>{r.shortage || '—'}</td>
                  <td>
                    <span className={'pill ' + tone[state(r)]}>{state(r)}</span>
                  </td>
                  <td>
                    <button
                      className="link"
                      onClick={() => (r.shortage ? plan(r) : ask(r.warehouse + ' ' + r.sku + ' 的可用库存'))}
                    >
                      {r.shortage ? '调拨建议' : '问数'}
                      <ArrowRight />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {rows.length === 0 && <p className="empty">未找到符合条件的库存</p>}
        <div className="pages">
          <button aria-label="上一页" disabled={!current} onClick={() => setPage(current - 1)}>
            <ChevronLeft />
          </button>
          {current + 1} / {max}
          <button aria-label="下一页" disabled={current === max - 1} onClick={() => setPage(current + 1)}>
            <ChevronRight />
          </button>
        </div>
      </section>
    </>
  )
}
