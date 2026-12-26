import { useEffect, useRef, useState } from 'react'
import {
  ArrowUp,
  ArrowUpRight,
  ArrowRight,
  Boxes,
  BookOpen,
  ChartNoAxesColumn,
  ChartBar,
  Check,
  ChevronDown,
  ClipboardCheck,
  Clock3,
  Copy,
  Database,
  Download,
  FileText,
  History,
  Layers3,
  ListChecks,
  MessageSquare,
  PanelRight,
  Menu,
  Settings2,
  Plus,
  Search,
  Sparkles,
  Table2,
  Truck,
  Warehouse,
  X,
  LoaderCircle,
  CircleCheck,
  CircleAlert,
} from 'lucide-react'
import { type Job, type Workspace, type Order, type Progress, names, time, fmt, exportCSV } from './model'
import type { Assessment } from './model'

const starters = [
  { title: '库存分析', text: '按仓库统计可用库存', icon: ChartNoAxesColumn, tone: 'mint' },
  { title: '缺货排查', text: '哪些商品缺货量最大？', icon: Boxes, tone: 'orange' },
  { title: '制度查询', text: '单次调拨上限是多少？', icon: BookOpen, tone: 'indigo' },
  { title: '采购前核查', text: '杭州仓 SKU-1001 需要外采多少？', icon: Truck, tone: 'sky' },
]
const steps: Record<string, string> = {
  route: '识别任务与查询口径',
  analyze: '分析业务数据',
  knowledge: '匹配制度版本',
  investigate: '并行核查库存与制度',
  decide: '复核调拨条件',
  inventory_agent: '库存分析',
  policy_agent: '制度检索',
  supply_agent: '选择调出仓',
  risk_agent: '风险复核',
  stock_snapshot: '读取多仓快照',
  inventory_query: '执行只读查询',
  policy_search: '检索制度条款',
  transfer_status: '核对调拨单',
}
const routes: Record<string, string> = {
  query: '库存分析',
  policy: '制度问答',
  assess: '采购前核查',
  transfer: '调拨建议',
  status: '调拨状态',
}
const sessions = (data: Workspace) =>
  data.tasks.filter((t, i, list) => list.findIndex((x) => x.session === t.session) === i)

export function RecentSessions({
  data,
  active,
  open,
}: {
  data: Workspace
  active?: string
  open: (id: string) => void
}) {
  const recent = sessions(data).slice(0, 5)
  if (!recent.length) return null
  return (
    <div className="ai-sessions">
      <div className="group">最近会话</div>
      {recent.map((t) => (
        <button
          title={t.question}
          key={t.id}
          className={t.session === active ? 'active' : ''}
          onClick={() => open(t.id)}
        >
          <MessageSquare />
          <span>{t.question}</span>
        </button>
      ))}
    </div>
  )
}
function Mark() {
  return (
    <span className="ai-mark">
      <Layers3 />
      <Sparkles />
    </span>
  )
}
function CopyButton({ text, label = '复制回答' }: { text: string; label?: string }) {
  const [message, setMessage] = useState('')
  return (
    <button
      className="ai-subtle"
      title={label}
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text)
          setMessage('已复制')
        } catch {
          setMessage('请手动复制')
        }
        setTimeout(() => setMessage(''), 2000)
      }}
    >
      {message === '已复制' ? <Check /> : <Copy />}
      {message || label}
    </button>
  )
}
function ProgressList({ items }: { items: Progress[] }) {
  return (
    <div className="ai-progress" aria-live="polite">
      {items.map((x) => (
        <div key={x.id}>
          {x.state === 'running' ? (
            <LoaderCircle className="spin" />
          ) : x.state === 'done' ? (
            <CircleCheck />
          ) : (
            <CircleAlert />
          )}
          <span>{steps[x.step] || x.step}</span>
          <small>{x.ms != null ? Math.round(x.ms) + ' ms' : '执行中'}</small>
        </div>
      ))}
    </div>
  )
}
function QueryResult({ job, data }: { job: Job; data: Workspace }) {
  const [grid, setGrid] = useState(false)
  const result = job.result
  const rows = result.data?.rows || []
  const metric = data.metrics[result.plan?.metric || ''] || '查询结果'
  if (!rows.length) return null
  const max = Math.max(...rows.map((x) => x.value ?? 0), 1)
  const csv = () =>
    exportCSV('StockPilot-' + metric, [
      ['分组', metric + '（件）'],
      ...rows.map((x) => [x.bucket || '合计', x.value ?? '']),
    ])
  return (
    <section className="ai-query">
      <div className="split">
        <b>
          {metric} <small>件 · {rows.length} 组</small>
        </b>
        <div className="ai-toolbar">
          <button aria-label="条形图" aria-pressed={!grid} onClick={() => setGrid(false)}>
            <ChartBar />
          </button>
          <button aria-label="结果表格" aria-pressed={grid} onClick={() => setGrid(true)}>
            <Table2 />
          </button>
          <button aria-label="导出问数结果" title="导出 CSV" onClick={csv}>
            <Download />
          </button>
        </div>
      </div>
      {grid ? (
        <div className="ai-list">
          <table>
            <thead>
              <tr>
                <th>分组</th>
                <th>{metric}（件）</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.bucket || 'all'}>
                  <td>{row.bucket || '合计'}</td>
                  <td>{row.value == null ? '—' : fmt(row.value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="ai-bars">
          {rows.map((x) => (
            <div key={x.bucket || 'all'}>
              <span>{x.bucket || '合计'}</span>
              <div>
                <i style={{ width: (100 * (x.value || 0)) / max + '%' }} />
              </div>
              <strong>{x.value == null ? '—' : fmt(x.value)}</strong>
            </div>
          ))}
        </div>
      )}
      <details>
        <summary>
          <Database />
          查询 SQL · {result.data?.source}
        </summary>
        <pre>{result.data?.sql}</pre>
        <div className="split wrap">
          <small>
            参数　{JSON.stringify(result.data?.params)} · 失败 {result.data?.repairs.length || 0} 次
          </small>
          <CopyButton text={result.data?.sql || ''} label="复制 SQL" />
        </div>
        {result.data?.repairs.map((v, i) => (
          <p key={i}>
            第 {i + 1} 次　{String((v as { error?: string }).error || '未通过校验')}
          </p>
        ))}
      </details>
    </section>
  )
}
function PurchaseCheck({
  check,
  warehouses,
  ask,
}: {
  check: Assessment
  warehouses: Workspace['warehouses']
  ask: (question: string) => void
}) {
  const [prices, setPrices] = useState(['', '', ''])
  const source = check.first_source && warehouses[check.first_source]
  const [buy, replacement, freight] = prices.map((s) => Math.round(Number(s) * 100))
  const valid = prices.every((s) => /^\d{1,9}(?:\.\d{1,2})?$/.test(s))
  const difference = (buy - replacement) * check.first_qty - freight
  return (
    <section className="ai-proposal">
      <div className="ai-numbers">
        {[
          ['核查需求', check.need],
          ['内部可补', check.covered],
          ['仍需补足', check.uncovered],
          ['首笔可调', check.first_qty],
        ].map(([label, qty]) => (
          <div key={label}>
            <small>{label}</small>
            <b>
              {qty} <em>件</em>
            </b>
          </div>
        ))}
      </div>
      {source && check.first_qty > 0 && (
        <>
          <details className="purchase-cost">
            <summary>比较首笔 {check.first_qty} 件的成本（可选）</summary>
            <p>仅在两种方式都能按期到货时比较。调出仓补回同样库存的成本由你估算，金额仅在本页计算。</p>
            <div>
              {['外采到仓价（元/件）', '补回成本（元/件）', '调拨运杂费（元/单）'].map((label, i) => (
                <label key={label}>
                  {label}
                  <input
                    inputMode="decimal"
                    value={prices[i]}
                    maxLength={12}
                    onChange={(e) => setPrices(prices.map((s, j) => (i === j ? e.target.value : s)))}
                  />
                </label>
              ))}
            </div>
            <output>
              {valid
                ? difference === 0
                  ? '两种方式成本相同'
                  : (difference > 0 ? '调拨' : '外采') + '预计少支出 ' + (Math.abs(difference) / 100).toFixed(2) + ' 元'
                : '请填入三项非负金额，最多保留两位小数。'}
            </output>
          </details>
          <div className="ai-approve">
            <small>
              {source} → {warehouses[check.target]} · 单笔上限 {check.limit} 件
            </small>
            <button
              className="primary"
              onClick={() =>
                ask(
                  '从' +
                    source +
                    '向' +
                    warehouses[check.target] +
                    '申请调拨 ' +
                    check.sku +
                    ' ' +
                    check.first_qty +
                    '件',
                )
              }
            >
              复核并申请 {check.first_qty} 件
            </button>
          </div>
        </>
      )}
    </section>
  )
}
type Actions = { decide: (yes: boolean) => void; receive: (o: Order) => void }
function Proposal({ job, data, decide, receive }: { job: Job; data: Workspace } & Actions) {
  const r = job.result,
    rec = r.proposal
  if (!rec?.qty) return null
  const order = data.orders.find((x) => x.task === job.id)
  return (
    <section className="ai-proposal">
      <div className="split">
        <div className="row">
          <span className="ai-mini">
            <Boxes />
          </span>
          <div>
            <b>{rec.product}</b>
            <small>{rec.sku}</small>
          </div>
        </div>
        <small>方案 v{r.revision}</small>
      </div>
      <div className="ai-route">
        <div>
          <small>调出仓</small>
          <strong>{data.warehouses[rec.source]}</strong>
        </div>
        <div>
          <b>{rec.qty} 件</b>
          <span>
            <Truck />
            <ArrowRight />
          </span>
        </div>
        <div>
          <small>调入仓</small>
          <strong>{data.warehouses[rec.target]}</strong>
        </div>
      </div>
      <div className="ai-numbers">
        {[
          ['调出能力', rec.capacity],
          ['调入缺口', rec.shortage],
          ['单次上限', rec.limit],
          ['调后缺口', Math.max(0, rec.shortage - rec.qty)],
        ].map(([t, v]) => (
          <div key={t}>
            <small>{t}</small>
            <b>
              {v} <em>件</em>
            </b>
          </div>
        ))}
      </div>
      <div className="ai-calc">
        可调 {rec.capacity} = 可用 {rec.source_available} − 安全库存 {rec.source_safety} − 缓冲 {rec.buffer}
        <br />
        缺口 {rec.shortage} = 安全库存 {rec.target_safety} − 可用 {rec.destination_available} − 在途{' '}
        {rec.incoming}
      </div>
      {job.status === 'approval' && (
        <div className="ai-approve">
          <small>调拨制度 v{rec.policy}</small>
          <button onClick={() => decide(false)}>驳回</button>
          <button className="primary" onClick={() => decide(true)}>
            <Check />
            {data.config.oidc && rec.qty >= data.config.threshold && !r.stage
              ? '提交初审'
              : r.stage === 2
                ? '主管复核并发货'
                : '审批并发货'}
          </button>
        </div>
      )}
      {order && (
        <div className="ai-approve">
          <small>
            {order.id} · {names[order.status]}
          </small>
          {order.status === 'in_transit' && (
            <button className="primary" onClick={() => receive(order)}>
              确认签收
            </button>
          )}
        </div>
      )}
    </section>
  )
}
function Inspector({ job, close, selected }: { job: Job; close: () => void; selected?: { id: string } }) {
  const r = job.result
  const citations = r.rules?.hits || []
  const [tab, select] = useState(citations.length > 0 && r.plan?.route === 'policy' ? 'sources' : 'steps')
  useEffect(() => {
    if (selected) select('sources')
  }, [selected])
  useEffect(() => {
    if (selected && tab === 'sources')
      document.getElementById('source-' + selected.id)?.scrollIntoView({ block: 'nearest' })
  }, [tab, selected])
  const hybrid = r.rules?.mode === 'hybrid'
  const source = hybrid
    ? (r.rules?.backend === 'milvus-server'
        ? 'Milvus Standalone'
        : r.rules?.backend === 'milvus-lite'
          ? 'Milvus Lite'
          : 'Milvus') + ' · BM25 · BGE 重排'
    : 'BM25'
  return (
    <aside className="ai-inspect">
      <div className="split">
        <h2>
          <ListChecks />
          任务详情
        </h2>
        <button className="ai-subtle" onClick={close} aria-label="收起详情">
          <X />
        </button>
      </div>
      <div className="ai-tabs">
        <button aria-pressed={tab === 'steps'} onClick={() => select('steps')}>
          执行过程
        </button>
        {!!citations.length && (
          <button aria-pressed={tab === 'sources'} onClick={() => select('sources')}>
            制度依据 <b>{citations.length}</b>
          </button>
        )}
      </div>
      {tab === 'steps' ? (
        <>
          <div className="ai-observe">
            <span>{r.origin || '库存服务'}</span>
            <span>
              <Clock3 />
              {r.elapsed_ms ?? 0} ms
            </span>
          </div>
          <ol>
            {r.steps?.map((step, i) => (
              <li key={i}>
                <CircleCheck />
                <strong>{step.agent}</strong>
                <p>{step.detail}</p>
              </li>
            ))}
            {job.approvals?.map((a) => (
              <li key={a.revision + '-' + a.stage}>
                <ClipboardCheck />
                <strong>
                  方案 v{a.revision} · {a.stage === 1 ? '初审' : '复审'}
                </strong>
                <p>
                  {a.actor} · {a.approved ? '已通过' : '已驳回'}
                </p>
              </li>
            ))}
            <li className="ai-end">
              <Clock3 />
              <strong>{names[job.status]}</strong>
            </li>
          </ol>
          {r.trace_id && (
            <div className="ai-trace">
              追踪 ID<code>{r.trace_id}</code>
              <CopyButton text={r.trace_id} label="复制追踪 ID" />
            </div>
          )}
        </>
      ) : (
        <>
          <div className="ai-source-info">
            <BookOpen /> {r.rules?.day} · {source}
          </div>
          {citations.map((c) => (
            <div
              className={'ai-source ' + (selected?.id === c.id ? 'ai-highlight' : '')}
              id={'source-' + c.id}
              key={c.id}
            >
              <small>{c.id}</small>
              <b>{c.title}</b>
              <p>{c.text}</p>
            </div>
          ))}
        </>
      )}
    </aside>
  )
}

type Props = Actions & {
  data: Workspace
  job?: Job
  busy: boolean
  showMenu: () => void
  showSettings: () => void
  pendingText: string
  steps: Progress[]
  ask: (q: string) => void
  open: (id: string) => void
  fresh: () => void
}
export function Assistant({
  data,
  job,
  busy,
  steps: live,
  showMenu,
  showSettings,
  pendingText,
  ask,
  open,
  fresh,
  decide,
  receive,
}: Props) {
  const [text, edit] = useState(''),
    [history, showHistory] = useState(false),
    [search, filter] = useState('')
  const [citation, setCitation] = useState<{ task: string; id: string }>()
  const [inspecting, inspect] = useState(window.innerWidth >= 1130)
  const input = useRef<HTMLTextAreaElement>(null)
  const focus = useRef<HTMLDivElement>(null)
  const r = job?.result,
    home = !job && !busy
  const orders = data.orders.find((o) => o.task === job?.id)
  const turns = data.tasks.filter((t) => t.session === job?.session).reverse()
  const prior = turns.slice(
    0,
    Math.max(0, turns.findIndex((t) => t.id === job?.id) + (busy && job?.status !== 'clarify' ? 1 : 0)),
  )
  const products = [...new Map(data.stock.map((x) => [x.sku, x.product])).entries()].sort()
  const show = !!job && !!r && inspecting && !busy
  const send = (q: string) => {
    if (!q.trim() || busy) return
    edit('')
    ask(q.trim())
  }
  const insert = (token: string) => {
    edit((v) => (v.trim() + ' ' + token + ' ').trimStart())
    input.current?.focus()
  }
  const reset = () => {
    edit('')
    fresh()
    setTimeout(() => input.current?.focus(), 0)
  }
  useEffect(() => {
    const shortcut = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        showHistory(false)
        if (window.innerWidth < 1130) inspect(false)
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        filter('')
        showHistory(true)
      }
    }
    window.addEventListener('keydown', shortcut)
    return () => window.removeEventListener('keydown', shortcut)
  }, [])
  useEffect(() => {
    if (job?.id || busy) focus.current?.scrollIntoView({ block: 'start' })
  }, [job?.id, busy])
  const composer = (
    <div className="ai-compose-wrap">
      <div className="ai-compose">
        <textarea
          ref={input}
          rows={home ? 3 : 2}
          aria-label="向 StockPilot 提问"
          maxLength={300}
          value={text}
          disabled={busy}
          placeholder={
            busy
              ? '正在执行任务…'
              : job?.status === 'clarify'
                ? '补充仓库和商品，例如杭州仓 SKU-1001'
                : home
                  ? '输入库存问题，或描述一项调拨需求…'
                  : '继续追问，例如「那上海仓呢？」'
          }
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault()
              send(text)
            }
          }}
          onChange={(e) => edit(e.target.value)}
        />
        <div className="ai-compose-tools">
          <label title="在问题中插入仓库">
            <Warehouse />
            仓库
            <ChevronDown />
            <select disabled={busy} aria-label="插入仓库" value="" onChange={(e) => insert(e.target.value)}>
              <option value="" disabled>
                选择仓库
              </option>
              {Object.values(data.warehouses).map((w) => (
                <option key={w}>{w}</option>
              ))}
            </select>
          </label>
          <label title="在问题中插入商品编号">
            <Boxes />
            商品
            <ChevronDown />
            <select disabled={busy} aria-label="插入商品" value="" onChange={(e) => insert(e.target.value)}>
              <option value="" disabled>
                选择商品
              </option>
              {products.map(([k, v]) => (
                <option key={k} value={k}>
                  {k} · {v}
                </option>
              ))}
            </select>
          </label>
          <span />
          <small>{data.config.model ? 'Qwen3 · ' + data.config.model : '本地规则'}</small>
          <button
            aria-label="发送问题"
            className="ai-send primary"
            disabled={busy || !text.trim()}
            onClick={() => send(text)}
          >
            {busy ? <LoaderCircle className="spin" /> : <ArrowUp />}
          </button>
        </div>
      </div>
      {!home && <small>Enter 发送 · Shift + Enter 换行 · 库存变动需审批</small>}
    </div>
  )
  return (
    <div className={'ai-shell ' + (home ? 'ai-home' : 'ai-conversation')}>
      <div className="ai-head">
        <button className="mobile" onClick={showMenu} aria-label="菜单">
          <Menu />
        </button>
        <h1>智能助手</h1>
        {r?.plan && <span>{routes[r.plan.route]}</span>}
        <i />
        <button onClick={showSettings} title="运行配置" aria-label="运行配置">
          <Settings2 />
          <span>模拟数据</span>
        </button>
        <button
          onClick={() => {
            filter('')
            showHistory(true)
          }}
          aria-label="查找会话"
          title="查找会话 (Ctrl + K)"
        >
          <History />
          <span>历史会话</span>
        </button>
        {job && !busy && (
          <button aria-pressed={inspecting} onClick={() => inspect(!inspecting)} aria-label="任务详情">
            <PanelRight />
            <span>任务详情</span>
          </button>
        )}
        <button onClick={reset} disabled={busy}>
          <Plus />
          新会话
        </button>
      </div>
      {home ? (
        <div className="ai-start">
          <div className="ai-intro">
            <Mark />
            <h2>想了解哪些库存情况？</h2>
            <p>
              可查询 {Object.keys(data.warehouses).length} 个仓库、{products.length} 个
              SKU，核对制度并生成调拨建议
            </p>
          </div>
          {composer}
          <div className="ai-starters">
            {starters.map((x) => (
              <button key={x.title} onClick={() => send(x.text)}>
                <span className={x.tone}>
                  <x.icon />
                </span>
                <div>
                  <b>{x.title}</b>
                  <small>{x.text}</small>
                </div>
                <ArrowUpRight />
              </button>
            ))}
          </div>
          <small className="ai-hint">Enter 发送 · Shift + Enter 换行 · Ctrl + K 查找会话</small>
        </div>
      ) : (
        <div className={'ai-stage ' + (show ? 'with-aside' : '')}>
          <div className="ai-thread">
            <div className="ai-dialogue">
              {prior.map((t) => (
                <div className="ai-past" key={t.id}>
                  <div className="question">{t.question}</div>
                  <div className="ai-speaker">
                    <Mark />
                    StockPilot
                  </div>
                  <p>{t.answer}</p>
                  <button className="ai-subtle" onClick={() => open(t.id)}>
                    查看这次分析 <ArrowUpRight />
                  </button>
                </div>
              ))}
              <div ref={focus} className="ai-now">
                <div className="question">{busy ? pendingText : r?.question || job?.question}</div>
                <article className="answer">
                  <div className="ai-speaker">
                    <Mark />
                    StockPilot <small>{busy ? '执行中' : job ? names[job.status] : ''}</small>
                  </div>
                  {busy ? (
                    <ProgressList items={live} />
                  ) : job && r ? (
                    <div className="ai-body">
                      <p className="summary">
                        {orders?.status === 'received'
                          ? orders.id + ' 已签收入库。'
                          : r.answer || '任务暂时没有返回结果。'}
                      </p>
                      {r.assessment && (
                        <PurchaseCheck key={job.id} check={r.assessment} warehouses={data.warehouses} ask={send} />
                      )}
                      <Proposal job={job} data={data} receive={receive} decide={decide} />
                      <QueryResult key={job.id} job={job} data={data} />
                      {!!r.rules?.hits.length && (
                        <div className="ai-cites">
                          {r.rules.hits.map((c) => (
                            <button
                              title={c.text}
                              key={c.id}
                              onClick={() => {
                                inspect(true)
                                setCitation({ task: job.id, id: c.id })
                              }}
                            >
                              <FileText />
                              {c.id}
                            </button>
                          ))}
                        </div>
                      )}
                      <div className="ai-tools">
                        <CopyButton text={r.answer || ''} />
                        <button className="ai-subtle" onClick={() => inspect(true)}>
                          <ListChecks />
                          查看依据
                        </button>
                      </div>
                    </div>
                  ) : null}
                </article>
              </div>
            </div>
            {composer}
          </div>
          {show && job && (
            <>
              <button className="ai-mask" aria-label="关闭任务详情" onClick={() => inspect(false)} />
              <Inspector
                key={job.id}
                job={job}
                selected={citation?.task === job.id ? citation : undefined}
                close={() => inspect(false)}
              />
            </>
          )}
        </div>
      )}
      {history && (
        <div className="shade center" onClick={() => showHistory(false)}>
          <section
            role="dialog"
            aria-label="历史会话"
            className="panel modal ai-find"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="split">
              <h2>
                <Search />
                查找会话
              </h2>
              <button className="ai-subtle" aria-label="关闭" onClick={() => showHistory(false)}>
                <X />
              </button>
            </div>
            <input
              autoFocus
              placeholder="搜索问题、商品或仓库"
              value={search}
              onChange={(e) => filter(e.target.value)}
            />
            {data.tasks
              .filter((t) => t.question.toLowerCase().includes(search.toLowerCase()))
              .map((t) => (
                <button
                  key={t.id}
                  onClick={() => {
                    showHistory(false)
                    open(t.id)
                  }}
                >
                  <MessageSquare />
                  <span>{t.question}</span>
                  <small>{time(t.updated)}</small>
                </button>
              ))}
            {!data.tasks.some((t) => t.question.toLowerCase().includes(search.toLowerCase())) && (
              <p>没有找到会话</p>
            )}
          </section>
        </div>
      )}
    </div>
  )
}
