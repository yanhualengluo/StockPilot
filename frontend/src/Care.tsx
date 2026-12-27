import { useEffect, useState, useRef } from 'react'
import {
  ArrowRight,
  ArrowUpRight,
  ChartNoAxesCombined,
  Check,
  ChevronRight,
  CircleCheckBig,
  ClipboardList,
  Clock3,
  FileCheck2,
  KeyRound,
  Layers3,
  Package,
  PackageCheck,
  Plus,
  RefreshCw,
  Search,
  Send,
  Truck,
  X,
} from 'lucide-react'
import * as ec from 'echarts/core'
import { BarChart } from 'echarts/charts'
import { TooltipComponent, GridComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import { api, makeId, time } from './model'
import { OrderHistory } from './OrderHistory'
import { CareAdvice } from './CareAdvice'
import { CareInvestigation } from './CareInvestigation'
import { CareConsult, ConsultationResult, type Followup, type ResponseItem } from './CareConsult'
import './care.css'

type Line = {
  category: string
  ref: string
  order_no: string
  model: string
  edition: string
  name: string
  warehouse: string
  units: number
  delivered: string | null
}
type Order = Line & {
  parts: {
    name: string
    code: string
    box: string
    instruction: string
    expected: number
    spec?: { length_mm?: number; side?: string; compartment?: string; thread?: string }
  }[]
  parcels: { box: string; tracking: string; delivered: string | null }[]
  policy: { version: string; days: number } | null
  history: { id: string; code: string; status: string; qty?: number; tracking?: string }[]
}
type Row = {
  id: string
  ref: string
  problem: string
  issue: string
  status: string
  updated: string
  code?: string
}
type Data = {
  followups: Followup[]
  orders: Line[]
  more_orders: boolean
  more_tickets: boolean
  tickets: Row[]
  counts: Record<string, number>
  today: string
  model?: string
  review: boolean
  demo: boolean
  vision: boolean
}
type Ticket = Row & {
  order: Order
  reason: string
  revision: number
  claimed?: number
  suggestion: { consultation?: ResponseItem; candidates?: string[]; method?: string; code?: string }
  proposal?: {
    warehouse: string
    available: number
    qty: number
    prior: number
    total_fen: number
    unit_fen: number
    freight_fen: number
    policy: string
  }
  replacement?: { qty: number; warehouse: string; tracking: string; approved_by: string; total_fen: number }
  actions: { status: string; at: string; actor: string; reason: string; revision: number }[]
}
const names: Record<string, string> = {
  clarify: '待核对',
  waiting: '等到货',
  review: '待审批',
  manual: '转人工',
  covered: '已覆盖',
  rejected: '已驳回',
  closed: '已关闭',
  allocated: '待发货',
  shipped: '运输中',
  received: '已签收',
}
const groups = [
  { label: '待核对', icon: ClipboardList, states: ['clarify', 'manual'] },
  { label: '等待到货', icon: Clock3, states: ['waiting'] },
  { label: '待审批', icon: FileCheck2, states: ['review'] },
  { label: '补发中', icon: Truck, states: ['allocated', 'shipped'] },
  { label: '已结束', icon: CircleCheckBig, states: ['covered', 'rejected', 'received', 'closed'] },
]
const money = (fen: number) => '¥' + (fen / 100).toFixed(2)
const open = (id: string) => (location.hash = 'care/' + id)
function Tag({ state }: { state: string }) {
  return <span className={'cs-tag cs-' + state}>{names[state]}</span>
}

export function Care({ hash }: { hash: string }) {
  const [data, setData] = useState<Data>(),
    [error, setError] = useState(''),
    [busy, setBusy] = useState(false),
    [settings, configure] = useState(false),
    [auth, setAuth] = useState(sessionStorage.getItem('sp-auth') || ''),
    [review, setReview] = useState(''),
    [search, find] = useState(''),
    [filter, pick] = useState(-1),
    [reload, refresh] = useState(0)
  const id = hash.split('/')[1],
    analysis = hash === '#care-analysis',
    historical = hash === '#care-history'
  const [inference, setInference] = useState<{ model: string; available: boolean }>()
  useEffect(() => {
    if (!data?.model) return
    let live = true
    api<{ model: string; available: boolean }>('care/inference')
      .then((v) => {
        if (live) setInference(v)
      })
      .catch(() => {
        if (live) setInference(undefined)
      })
    return () => {
      live = false
    }
  }, [data?.model, reload])
  const queryId = useRef(0)
  const activePath = useRef('')
  const params = new URLSearchParams()
  if (search.trim()) params.set('search', search.trim())
  if (filter >= 0) groups[filter].states.forEach((s) => params.append('state', s))
  const path = 'care/workspace?' + params
  activePath.current = path
  async function load() {
    const seq = ++queryId.current
    const w = await api<Data>(activePath.current)
    if (seq === queryId.current) setData(w)
  }
  useEffect(() => {
    const timer = setTimeout(
      () =>
        load().catch((e) => {
          setError(e.message)
          if (!data) configure(true)
        }),
      search ? 180 : 0,
    )
    return () => clearTimeout(timer)
  }, [path])
  useEffect(() => {
    setError('')
    window.scrollTo(0, 0)
  }, [hash])
  async function run(fn: () => Promise<void>) {
    setBusy(true)
    setError('')
    try {
      await fn()
      await load()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  const rows = data?.tickets || []
  const reset = () => {
    find('')
    pick(-1)
  }
  return (
    <div className="care">
      <div className="cs-top">
        <div className="cs-wrap cs-bar">
          <a href="#care" className="cs-logo">
            <i>
              <Layers3 />
            </i>
            StockPilot
          </a>
          <div className="cs-tabs">
            <a className={analysis || historical ? '' : 'chosen'} href="#care">
              <ClipboardList />
              售后工单
            </a>
            <a className={analysis ? 'chosen' : ''} href="#care-analysis">
              <ChartNoAxesCombined />
              质量分析
            </a>
            <a className={historical ? 'chosen' : ''} href="#care-history">
              <Clock3 />
              历史回放
            </a>
            <a href="#home">
              库存调拨
              <ArrowUpRight />
            </a>
          </div>
          <div className="cs-flex cs-right">
            {historical ? (
              <span className="cs-tag">Olist · 只读</span>
            ) : (
              data?.demo && <span className="cs-demo">演示数据</span>
            )}
            <button className="cs-icon" onClick={() => configure(!settings)} aria-label="访问设置">
              <KeyRound />
            </button>
          </div>
        </div>
      </div>
      <div className="cs-wrap cs-body">
        {settings && (
          <div className="cs-card cs-settings">
            <b>访问设置</b>
            <input
              type="password"
              placeholder="访问密钥或登录令牌"
              value={auth}
              onChange={(e) => setAuth(e.target.value)}
            />
            <input
              type="password"
              placeholder="审批密钥或令牌"
              value={review}
              onChange={(e) => setReview(e.target.value)}
            />
            <button
              className="primary"
              onClick={() => {
                sessionStorage.setItem('sp-auth', auth)
                run(async () => {
                  await load()
                  configure(false)
                  refresh((v) => v + 1)
                })
              }}
            >
              连接
            </button>
            <button className="cs-icon" aria-label="关闭" onClick={() => configure(false)}>
              <X />
            </button>
          </div>
        )}
        {error && (
          <div role="alert" className="cs-error">
            {error}
            <button className="cs-icon" aria-label="关闭提示" onClick={() => setError('')}>
              <X />
            </button>
          </div>
        )}
        {data && (
          <>
            <div className="cs-title">
              <div>
                <h1>{historical ? '历史订单回放' : analysis ? '质量分析' : '售后工作台'}</h1>
                <p>
                  {historical
                    ? 'Olist 历史订单与模拟分箱核查'
                    : analysis
                      ? '按订单全部签收日统计，可追溯到原始工单。'
                      : '家具售后 · 安装排查与配件补发'}
                  {!historical && <span className="cs-date">{data.today}</span>}
                  {!historical && data.model && (
                    <span className={inference?.available ? 'cs-ready' : ''}>
                      {inference?.available ? inference.model + ' · 在线' : '模型未就绪'}
                    </span>
                  )}
                </p>
              </div>
              <div className="cs-flex">
                {!analysis && !historical && (
                  <button
                    disabled={busy}
                    onClick={() => run(async () => refresh((v) => v + 1))}
                    className="cs-icon"
                    aria-label="刷新"
                  >
                    <RefreshCw />
                  </button>
                )}
                <button
                  disabled={busy}
                  className="primary"
                  onClick={() => {
                    reset()
                    location.hash = 'care'
                    refresh((v) => v + 1)
                  }}
                >
                  <Plus />
                  新建工单
                </button>
              </div>
            </div>
            {historical ? (
              <OrderHistory />
            ) : analysis ? (
              <Analysis />
            ) : (
              <>
                <div className="cs-stats">
                  {groups.map(({ icon: Icon, states, label }, i) => (
                    <button
                      key={i}
                      className={filter === i ? 'chosen' : ''}
                      onClick={() => pick(filter === i ? -1 : i)}
                    >
                      <i>
                        <Icon />
                      </i>
                      <div>
                        {label}
                        <strong>{states.reduce((n, s) => n + (data.counts[s] || 0), 0)}</strong>
                      </div>
                    </button>
                  ))}
                </div>
                <div className="cs-columns">
                  <div className="cs-card cs-queue">
                    <div className="cs-pad">
                      <div className="cs-split">
                        <h2>
                          {filter < 0 ? '最近工单' : groups[filter].label}
                          <small>
                            {rows.length}
                            {data.more_tickets ? '+' : ''}
                          </small>
                        </h2>
                        {(search || filter >= 0) && (
                          <button className="link" onClick={reset}>
                            清除筛选
                          </button>
                        )}
                      </div>
                      <div className="cs-find">
                        <Search />
                        <input
                          type="search"
                          maxLength={100}
                          placeholder="搜索订单、配件或描述"
                          value={search}
                          onChange={(e) => find(e.target.value)}
                        />
                      </div>
                    </div>
                    <div className="cs-scroll">
                      {rows.map((t) => (
                        <button
                          key={t.id}
                          disabled={busy}
                          className={'cs-row ' + (id === t.id ? 'chosen' : '')}
                          onClick={() => open(t.id)}
                        >
                          <span className="cs-split">
                            <b>{t.ref}</b>
                            <Tag state={t.status} />
                          </span>
                          <span className="cs-detail">{t.problem}</span>
                          <span className="cs-split">
                            <small>
                              {t.issue === 'missing' ? '缺件' : '错件'}
                              {t.code ? ' · ' + t.code : ''}
                            </small>
                            <small>{time(t.updated)}</small>
                          </span>
                        </button>
                      ))}
                      {!rows.length && <p className="cs-pad">没有匹配的工单</p>}
                    </div>
                  </div>
                  <TicketForm
                    key={(id || 'new') + reload}
                    {...{ data, id, run, busy, setError, review, reset }}
                  />
                </div>
              </>
            )}
          </>
        )}
      </div>
    </div>
  )
}

type FormProps = {
  data: Data
  id?: string
  run: (fn: () => Promise<void>) => Promise<void>
  busy: boolean
  setError: (s: string) => void
  review: string
  reset: () => void
}
function TicketForm({ data, id, run, busy, setError, review, reset }: FormProps) {
  const [ref, setRef] = useState(
      data.orders.find((o) => o.ref === sessionStorage.getItem('care-active-line'))?.ref ||
        data.orders[0]?.ref ||
        '',
    ),
    [custom, setCustom] = useState(''),
    [ticket, setTicket] = useState<Ticket>(),
    [line, setLine] = useState<Order>(),
    [text, describe] = useState(''),
    [issue, type] = useState('diagnose'),
    [code, select] = useState(''),
    [count, qty] = useState(1),
    [tracking, waybill] = useState(''),
    [approve, ask] = useState(false)
  const request = useRef({ payload: '', key: '' })
  const [followups, setFollowups] = useState(data.followups)
  const [resumed, reopen] = useState(0)
  const received = followups.some((item) => item.ref === ref && item.stage === 'review')
  useEffect(() => setFollowups(data.followups), [data.followups])
  useEffect(() => {
    if (id || busy || !followups.some((item) => item.stage === 'waiting')) return
    let live = true
    const timer = window.setInterval(async () => {
      try {
        const items = await api<Followup[]>('care/followups')
        if (live) setFollowups(items)
      } catch (e) {
        if (live) setError((e as Error).message)
      }
    }, 4000)
    return () => {
      live = false
      window.clearInterval(timer)
    }
  }, [id, busy, followups])
  function show(t: Ticket) {
    setTicket(t)
    setLine(t.order)
    select(
      t.code ||
        (t.issue === 'missing' && ['名称与别名', '配件编号'].includes(t.suggestion.method || '')
          ? t.suggestion.code
          : '') ||
        '',
    )
    qty(t.claimed || 1)
    ask(false)
  }
  useEffect(() => {
    let active = true
    const fail = (e: Error) => {
      if (active) setError(e.message)
    }
    if (id)
      api<Ticket>('care/cases/' + id)
        .then((t) => {
          if (active) show(t)
        })
        .catch(fail)
    else if (ref)
      api<Order>('care/lines/' + ref)
        .then((r) => {
          if (active) setLine(r)
        })
        .catch(fail)
    return () => {
      active = false
    }
  }, [id, ref, received])
  function create(from?: { item: ResponseItem; key: string; turn: number }) {
    const payload = from
      ? {
          ref,
          issue: from.item.issue,
          problem: from.item.query,
          consultation: { key: from.key, turn: from.turn },
        }
      : { ref, issue, problem: text }
    if (JSON.stringify(payload) !== request.current.payload)
      request.current = { payload: JSON.stringify(payload), key: makeId() }
    run(async () => {
      const t = await api<Ticket>('care/cases', payload, request.current.key)
      if (from) sessionStorage.removeItem('care-session-' + ref)
      reset()
      open(t.id)
    })
  }
  function act(path: string, body = {}) {
    run(async () =>
      show(
        await api<Ticket>(
          'care/cases/' + id + '/' + path,
          { revision: ticket!.revision, ...body },
          undefined,
          review,
        ),
      ),
    )
  }
  function sign(box: string) {
    if (!line || !window.confirm('确认已收到 ' + box + ' 箱？')) return
    run(async () => {
      setLine(
        await api<Order>('care/lines/' + line.ref + '/parcels/' + box + '/receive', {}, undefined, review),
      )
    })
  }
  function changeRef(value: string) {
    if (value === ref && line) return
    setLine(undefined)
    setRef(value)
    describe('')
    type('diagnose')
    sessionStorage.setItem('care-active-line', value)
  }
  function resume(item: Followup) {
    sessionStorage.setItem('care-session-' + item.ref, item.key)
    changeRef(item.ref)
    type('diagnose')
    reopen((n) => n + 1)
    if (item.stage === 'failed') {
      run(async () => {
        await api('care/lines/' + item.ref + '/consult/' + item.key + '/retry', {})
      })
    }
  }
  const p = ticket?.proposal,
    r = ticket?.replacement
  const choices = ticket?.suggestion.candidates || []
  const selected = line?.parts.find((o) => o.code === code)
  const examples =
    line?.category === '书桌'
      ? ['桌脚只收到三根', '连接件尺寸不符']
      : ['挂衣服的铁棍少了一根', '少了两颗固定螺丝']
  const quickExamples = data.demo && (
    <div className={'cs-examples' + (issue === 'diagnose' ? ' cs-quick' : '')}>
      <small>{issue === 'diagnose' ? '直接建单试填' : '试填'}</small>
      {examples.map((e) => (
        <button
          key={e}
          onClick={() => {
            describe(e)
            type(e.includes('不符') ? 'wrong' : 'missing')
          }}
        >
          {e}
        </button>
      ))}
    </div>
  )
  const diagnosing = !ticket && issue === 'diagnose'
  const current = ticket?.status || ''
  const confirmable = ['waiting', 'manual', 'clarify'].includes(current)
  return (
    <div className="cs-card cs-edit">
      <div className="cs-pad cs-split">
        <h2>
          {id ? '处理工单' : '新建售后工单'}
          {ticket && <Tag state={current} />}
        </h2>
        {ticket ? (
          <small>
            {ticket.id.slice(0, 12)} · 第 {ticket.revision} 版
          </small>
        ) : (
          <small>{data.model ? '模型辅助核对' : '按订单版本核对'}</small>
        )}
      </div>
      <fieldset disabled={busy}>
        {!id && followups.length > 0 && (
          <div className="cs-followups" aria-label="我的到货跟进">
            <b>我的到货跟进 · {followups.length}</b>
            <div className="cs-flex">
              {followups.map((item) => (
                <button key={item.ref + '/' + item.key} onClick={() => resume(item)} data-stage={item.stage}>
                  {item.ref} ·{' '}
                  {item.stage === 'failed'
                    ? '重试核查'
                    : item.stage === 'review'
                      ? '已签收，待回访'
                      : '等 ' + item.boxes.join('、') + ' 箱签收'}
                </button>
              ))}
            </div>
          </div>
        )}
        {!id && (
          <div className="cs-block">
            <label>订单商品</label>
            <select aria-label="订单商品" value={ref} onChange={(e) => changeRef(e.target.value)}>
              {ref && !data.orders.some((o) => o.ref === ref) && <option value={ref}>{ref}</option>}
              {data.orders.map((o) => (
                <option key={o.ref} value={o.ref}>
                  {o.ref}　{o.name}　{o.model} · {o.edition}
                </option>
              ))}
            </select>
            {data.more_orders && (
              <div className="cs-examples">
                <input
                  placeholder="输入列表外的完整订单商品编号"
                  value={custom}
                  maxLength={48}
                  onChange={(e) => setCustom(e.target.value)}
                />
                <button
                  disabled={!/^[A-Za-z0-9_-]+$/.test(custom)}
                  onClick={() => {
                    setError('')
                    changeRef(custom)
                  }}
                >
                  查找
                </button>
              </div>
            )}
            {!data.orders.length && (
              <p>
                请先通过 <a href="/docs">导入接口</a> 添加订单、商品清单和售后政策。
              </p>
            )}
          </div>
        )}
        {line && (
          <>
            <details
              key={line.ref + String(diagnosing)}
              className="cs-packages"
              open={!diagnosing || !line.delivered}
            >
              <summary className="cs-block" hidden={!diagnosing}>
                {line.warehouse} · {line.parcels.length} 箱 · {line.delivered ? '已全部签收' : '部分包裹在途'}
                {' · 查看包裹与历史工单'}
              </summary>
              <div className="cs-block">
                <div className="cs-product">
                  <div className="cs-flex">
                    <i>
                      <Package />
                    </i>
                    <div>
                      <b>
                        {line.name} × {line.units}
                      </b>
                      <small>
                        {line.ref}　·　{line.model} {line.edition}　·　{line.warehouse}
                      </small>
                    </div>
                  </div>
                  <div className="cs-boxes">
                    {line.parcels.map((b) => (
                      <div key={b.box}>
                        <PackageCheck />
                        <b>{b.box} 箱</b>
                        <span>{b.tracking}</span>
                        {b.delivered ? (
                          <em>已签收 · {b.delivered}</em>
                        ) : (
                          <>
                            <em className="cs-transit">运输中</em>
                            <button className="link" onClick={() => sign(b.box)}>
                              登记签收
                            </button>
                          </>
                        )}
                      </div>
                    ))}
                  </div>
                  {line.policy && (
                    <small>
                      全部签收后 {line.policy.days} 天内可申请补发 · {line.policy.version}
                    </small>
                  )}
                </div>
              </div>
              {line.history.some((row) => row.id !== id) && (
                <div className="cs-block">
                  <label>同一商品的其他工单</label>
                  {line.history
                    .filter((row) => row.id !== id)
                    .map((o) => (
                      <button key={o.id} className="cs-history" onClick={() => open(o.id)}>
                        {o.code || o.id.slice(0, 8)}
                        {o.qty ? ' × ' + o.qty : ''} {o.tracking} · {names[o.status]}
                        <ChevronRight />
                      </button>
                    ))}
                </div>
              )}
            </details>
            {!ticket ? (
              <div className="cs-block">
                <label>处理方式</label>
                <div className="cs-switch cs-method">
                  <button onClick={() => type('diagnose')} aria-pressed={issue === 'diagnose'}>
                    智能排查
                  </button>
                  <button onClick={() => type('missing')} aria-pressed={issue === 'missing'}>
                    缺少配件
                  </button>
                  <button onClick={() => type('wrong')} aria-pressed={issue === 'wrong'}>
                    配件错发
                  </button>
                </div>
                {issue === 'diagnose' ? (
                  <>
                    <CareConsult
                      key={line.ref + '/' + resumed}
                      followups={followups}
                      order={line.ref}
                      vision={data.vision}
                      busy={busy}
                      run={run}
                      example={
                        data.demo
                          ? line.category === '书桌'
                            ? '桌子晃动，是桌脚不平吗？'
                            : '柜门不齐，合页是不是发错了？'
                          : ''
                      }
                      transfer={(item, key, turn) => create({ item, key, turn })}
                    />
                    {quickExamples}
                  </>
                ) : (
                  <>
                    <label htmlFor="cs-text">客户描述</label>
                    <textarea
                      id="cs-text"
                      placeholder="描述缺少或收到错误的配件，可填写说明书编号、位置和尺寸。"
                      value={text}
                      maxLength={350}
                      onChange={(e) => describe(e.target.value)}
                    />
                    {quickExamples}
                    <div className="cs-controls">
                      <button className="primary" disabled={!text.trim()} onClick={() => create()}>
                        {busy ? '核对中…' : '创建并核对配件'}
                        <ArrowRight />
                      </button>
                    </div>
                  </>
                )}
              </div>
            ) : (
              <>
                <div className="cs-block cs-note">
                  <small>{ticket.issue === 'missing' ? '缺件' : '错件'} · 客户描述</small>
                  <b>{ticket.problem}</b>
                  <p role="status">{ticket.reason}</p>
                </div>
                {ticket.suggestion.consultation && (
                  <details className="cs-block cs-prior">
                    <summary>建单前的排查记录</summary>
                    <ConsultationResult item={ticket.suggestion.consultation} />
                  </details>
                )}
                {(confirmable || current === 'review') && (
                  <CareAdvice
                    key={JSON.stringify([ticket.id, ticket.revision, code, count, line.delivered])}
                    id={ticket.id}
                    revision={ticket.revision}
                    code={code}
                    count={count}
                    limit={selected?.expected || 0}
                    category={line.category}
                  />
                )}
                {confirmable && (
                  <div className="cs-block">
                    <label>
                      应发配件{' '}
                      <small>
                        {ticket.suggestion.method}
                        {choices.length > 1 && !code ? ' · 请向客户确认位置和尺寸' : ''}
                      </small>
                    </label>
                    <div className="cs-parts">
                      {[...line.parts]
                        .sort((a, b) => Number(choices.includes(b.code)) - Number(choices.includes(a.code)))
                        .map((part) => (
                          <button
                            className={code === part.code ? 'selected' : ''}
                            key={part.code}
                            onClick={() => {
                              select(part.code)
                              qty(1)
                            }}
                          >
                            <span className="cs-split">
                              <b>{part.name}</b>
                              {part.code === ticket.suggestion.code && part.code !== code && (
                                <small>
                                  {ticket.suggestion.method === '模型辅助识别' ? '模型候选' : '清单候选'} ·
                                  待核实
                                </small>
                              )}
                              {part.code === code && <Check />}
                            </span>
                            <small>
                              {part.code}　{part.box} 箱 · 应有 {part.expected} 件
                              {part.spec?.length_mm && ' · ' + part.spec.length_mm + ' mm'}
                              {part.spec?.thread && ' · ' + part.spec.thread}
                              {part.spec?.side && ' · ' + part.spec.side + '侧'}
                              {part.spec?.compartment && ' · ' + part.spec.compartment + '柜'}
                            </small>
                            <p>{part.instruction}</p>
                          </button>
                        ))}
                    </div>
                    <label>
                      该配件累计{ticket.issue === 'missing' ? '缺少' : '错发'}数量{' '}
                      <small>包含此前已申报的数量</small>
                    </label>
                    <div className="cs-flex cs-actions">
                      <input
                        aria-label="累计数量"
                        type="number"
                        min="1"
                        max={selected?.expected}
                        value={count || ''}
                        onChange={(e) => qty(Number(e.target.value))}
                      />
                      <button
                        className="primary"
                        disabled={
                          !selected || !Number.isInteger(count) || count < 1 || count > selected.expected
                        }
                        onClick={() => act('confirm', { code, claimed: count })}
                      >
                        核实并申请补发
                      </button>
                      <button
                        onClick={() => {
                          if (window.confirm('确认结束核查？')) act('close')
                        }}
                      >
                        结束核查
                      </button>
                    </div>
                  </div>
                )}
                {(p || r) && (
                  <div className="cs-block">
                    <label>{r ? '补发记录' : '待审方案'}</label>
                    <div className="cs-product">
                      <b>
                        {selected?.name} · {ticket.code} × {r?.qty || p?.qty}
                      </b>
                      <p>
                        {r?.warehouse || p?.warehouse}　预计费用 {money(r?.total_fen ?? p?.total_fen ?? 0)}{' '}
                        {r?.tracking && ' · 运单 ' + r.tracking}
                      </p>
                      {p && (
                        <small>
                          {p.policy}　·　单价 {money(p.unit_fen)}　·　运费 {money(p.freight_fen)}
                          　·　核查时可用 {p.available} 件
                        </small>
                      )}
                    </div>
                    {data.review && !review && <p>需要独立审批凭证时，请在右上角的访问设置中填写。</p>}
                    <div className="cs-controls">
                      {current === 'review' && (
                        <>
                          <button onClick={() => act('decision', { approve: false })}>驳回</button>
                          {approve ? (
                            <button className="primary" onClick={() => act('decision', { approve: true })}>
                              确认分配库存
                            </button>
                          ) : (
                            <button className="primary" onClick={() => ask(true)}>
                              批准补发
                            </button>
                          )}
                        </>
                      )}
                      {current === 'allocated' && (
                        <>
                          <input
                            placeholder="补发运单号"
                            value={tracking}
                            onChange={(e) => waybill(e.target.value)}
                          />
                          <button
                            className="primary"
                            disabled={!/^[A-Za-z0-9_-]{1,48}$/.test(tracking)}
                            onClick={() => act('ship', { tracking })}
                          >
                            登记发货
                          </button>
                        </>
                      )}
                      {current === 'shipped' && (
                        <button
                          className="primary"
                          onClick={() => {
                            if (window.confirm('确认补发配件已签收？')) act('receive')
                          }}
                        >
                          登记补发签收
                        </button>
                      )}
                    </div>
                  </div>
                )}
                <div className="cs-block">
                  <label>处理记录</label>
                  {[...ticket.actions].reverse().map((a) => (
                    <div key={a.revision} className="cs-log">
                      <Tag state={a.status} />
                      <div>
                        {a.reason}
                        <small>
                          {time(a.at)} · {a.actor}
                        </small>
                      </div>
                    </div>
                  ))}
                </div>
              </>
            )}
          </>
        )}
      </fieldset>
    </div>
  )
}

export type Point = { n: number; d: number; value: number | null }
export type Result = {
  metric: string
  definition: string
  unit: string
  sql: string
  params: { start: string; end: string; begin: string }
  plan: {
    dimension: 'all' | 'warehouse' | 'model' | 'category'
    metric: string
    days: number
    grain: 'summary' | 'day' | 'week'
    order: 'value' | 'rise' | 'fall'
    period: 'rolling' | 'last_month'
    category?: string
    model?: string
    warehouse?: string
  }
  rows: { bucket: string; current?: Point; previous?: Point; series: (Point & { start: string })[] }[]
  cases: (Row & { bucket: string; order_no: string })[]
  breakdown: {
    bucket: string
    model: string
    edition: string
    code?: string
    part?: string
    orders: number
    waited: number
  }[]
}
ec.use([BarChart, GridComponent, TooltipComponent, CanvasRenderer])
function Trend({ data, scope }: { data: Result; scope: string }) {
  const chartRef = useRef<HTMLDivElement>(null)
  const row = data.rows.find((r) => r.bucket === scope) || data.rows[0]
  const weekly = data.plan.grain === 'week'
  const label = row.bucket + ' · ' + data.metric + (weekly ? '周趋势' : '日趋势')
  useEffect(() => {
    if (!chartRef.current) return
    const chart = ec.init(chartRef.current)
    const points = new Map(row.series.map((p) => [p.start, p.value]))
    const dates: string[] = []
    const d = new Date(data.params.start)
    while (d.toISOString().slice(0, 10) <= data.params.end) {
      const date = d.toISOString().slice(0, 10)
      if (!weekly || d.getUTCDay() === 1 || !dates.length) dates.push(date)
      d.setUTCDate(d.getUTCDate() + 1)
    }
    chart.setOption({
      animation: false,
      grid: { top: 12, left: 4, bottom: 8, right: 12, containLabel: true },
      tooltip: { trigger: 'axis', renderMode: 'richText', axisPointer: { type: 'shadow' } },
      xAxis: {
        type: 'category',
        data: dates,
        axisLabel: { formatter: (date: string) => date.slice(5), hideOverlap: true },
      },
      yAxis: { type: 'value', min: 0, axisLabel: { formatter: '{value}' + data.unit } },
      series: [
        {
          name: data.metric,
          type: 'bar',
          barMaxWidth: 25,
          itemStyle: { color: '#16816b', borderRadius: [4, 4, 0, 0] },
          data: dates.map((date) => points.get(date) ?? null),
        },
      ],
    })
    const observer = new ResizeObserver(() => chart.resize())
    observer.observe(chartRef.current)
    return () => {
      observer.disconnect()
      chart.dispose()
    }
  }, [data, row, weekly])
  return (
    <div className="cs-trend">
      <b>{label}</b>
      {row.series.some((p) => p.value != null) ? (
        <div ref={chartRef} role="img" aria-label={label} style={{ height: 180 }} />
      ) : (
        <p>本期没有可计算的记录。</p>
      )}
      <small>
        {weekly ? '按周一分组，首尾只计区间内的日期。' : ''}没有记录的时段留空。
        {data.rows.length > 1 && '点击上方分组切换趋势。'}
      </small>
      {row.series.length > 0 && (
        <details>
          <summary>查看分期数值</summary>
          <div className="cs-series">
            {row.series.map((p) => (
              <div key={p.start} className="cs-split">
                <span>
                  {p.start}
                  {weekly ? ' 起' : ''}
                </span>
                <small>{data.unit === '%' ? p.n + ' / ' + p.d + ' 单' : p.d + ' 笔'}</small>
                <b>{p.value == null ? '—' : p.value.toFixed(2) + data.unit}</b>
              </div>
            ))}
          </div>
        </details>
      )}
    </div>
  )
}

const sample = [
  '近30天各仓库缺件率',
  '按型号看缺件投诉率',
  '近30天各品类错件率',
  '各仓库平均补发成本',
  '近30天各仓库缺件率趋势',
  '上月各仓库总补发成本',
]
function Analysis() {
  const [q, setQ] = useState(''),
    [data, setData] = useState<Result>(),
    [error, fail] = useState(''),
    [busy, setBusy] = useState(false),
    [scope, setScope] = useState(''),
    [asked, setAsked] = useState('')
  const request = useRef(0)
  async function lookup(question: string, follow = false) {
    const id = ++request.current
    fail('')
    setBusy(true)
    try {
      const d = await api<Result>('care/analysis', { question, previous: follow ? data?.plan : undefined })
      if (id === request.current) {
        setScope('')
        setData(d)
        setQ('')
        setAsked(question)
      }
    } catch (e) {
      fail((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  useEffect(() => {
    lookup(sample[0])
  }, [])
  function value(p?: Point) {
    return p?.value == null ? '—' : p.value.toFixed(2) + data?.unit
  }
  const max = Math.max(1, ...(data?.rows.map((r) => r.current?.value || 0) || []))
  const evidence = data?.cases.filter((c) => !scope || c.bucket === scope).slice(0, 25) || []
  const parts = data?.breakdown.filter((c) => !scope || c.bucket === scope).slice(0, 4) || []
  return (
    <div className="cs-analysis">
      <div className="cs-card cs-pad">
        <div className="cs-flex">
          <input
            placeholder="例如，最近30天哪个仓库的衣柜缺件率最高？"
            value={q}
            onChange={(e) => setQ(e.target.value)}
            onKeyDown={(e) => {
              if (!e.nativeEvent.isComposing && e.key === 'Enter' && !busy && q.trim()) lookup(q, true)
            }}
          />
          <button disabled={!q.trim() || busy} className="primary" onClick={() => lookup(q, true)}>
            <Send />
            查询
          </button>
        </div>
        <div className="cs-examples">
          {sample.map((s) => (
            <button key={s} disabled={busy} onClick={() => lookup(s)}>
              {s}
            </button>
          ))}
        </div>
        {error && (
          <p role="alert" className="cs-error">
            {error}。以下保留上次结果。
          </p>
        )}
      </div>
      {data && !busy && !error && <CareInvestigation key={scope} plan={data.plan} bucket={scope} />}
      {data && (
        <div className="cs-report">
          <div className="cs-card cs-pad">
            <div className="cs-split">
              <h2>{data.metric}</h2>
              <small>
                {data.plan.period === 'last_month' ? '上个自然月' : '近 ' + data.plan.days + ' 天'}
              </small>
            </div>
            <p>
              “{asked}”　
              {[data.plan.category, data.plan.model, data.plan.warehouse].filter(Boolean).join(' · ')}
            </p>
            <div className="cs-range">
              {data.params.start} — {data.params.end}　·　
              {data.plan.period === 'last_month' ? '对比前一个自然月' : '对比前 ' + data.plan.days + ' 天'}
              {data.plan.order !== 'value' &&
                (data.plan.order === 'rise' ? ' · 仅看上升，按涨幅排序' : ' · 仅看下降，按降幅排序')}
            </div>
            <div className="cs-rank">
              <div>分组</div>
              <div>本期</div>
              <div>上期</div>
              <div>变化</div>
            </div>
            {data.rows.map((r) => {
              const delta =
                r.current?.value != null && r.previous?.value != null
                  ? r.current.value - r.previous.value
                  : null
              return (
                <button
                  key={r.bucket}
                  className={'cs-rank ' + (r.bucket === scope ? 'chosen' : '')}
                  onClick={() => setScope(scope === r.bucket ? '' : r.bucket)}
                >
                  <b>{r.bucket}</b>
                  <div>
                    <b>{value(r.current)}</b>
                    <i style={{ width: ((r.current?.value || 0) * 100) / max + '%' }} />
                    {r.current && (
                      <small>
                        {data.unit === '%' ? r.current.n + ' / ' + r.current.d + ' 单' : r.current.d + ' 笔'}
                      </small>
                    )}
                  </div>
                  <div>{value(r.previous)}</div>
                  <span>
                    {delta == null
                      ? '—'
                      : (delta > 0 ? '+' : '') + delta.toFixed(2) + (data.unit === '%' ? ' 个百分点' : ' 元')}
                  </span>
                </button>
              )
            })}
            {!data.rows.length && (
              <p>
                {data.plan.order === 'value'
                  ? '两个时段内均没有符合条件的签收订单。'
                  : '没有符合变化方向且两期都有数据的分组。'}
              </p>
            )}
            {data.plan.grain !== 'summary' && data.rows.length > 0 && <Trend data={data} scope={scope} />}
            <div className="cs-explain">
              {data.definition}。{data.unit === '%' && '订单按组去重，跨组订单可出现在多个分组中。'}
              新签收订单的售后情况可能继续变化。
            </div>
            <div className="cs-examples">
              <small>继续查询</small>
              {['按型号呢', '按仓库呢', '按品类呢', '那近7天呢'].map((s) => (
                <button key={s} disabled={busy} onClick={() => lookup(s, true)}>
                  {s}
                </button>
              ))}
            </div>
            {!!parts.length && (
              <div className="cs-focus">
                <h2>
                  涉及配件<small>按本期关联订单数排列</small>
                </h2>
                {parts.map((p, i) => (
                  <div key={i} className="cs-split">
                    <div>
                      {p.part || '尚未确认配件'}
                      <small>
                        {p.bucket}　{p.model} {p.edition}　{p.code}
                      </small>
                    </div>
                    <div>
                      {p.orders} 单{!!p.waited && <small>{p.waited} 单曾等待到货</small>}
                    </div>
                  </div>
                ))}
                <small>同一订单可能涉及多个配件。数量集中只能帮助确定排查方向。</small>
              </div>
            )}
            <details>
              <summary>查看查询计划与 SQL</summary>
              <pre>
                {JSON.stringify(data.plan, null, 2)}
                {'\n\n'}
                {data.sql}
                {'\n\n'}
                {JSON.stringify(data.params, null, 2)}
              </pre>
            </details>
          </div>
          <div className="cs-card">
            <div className="cs-pad">
              <h2>
                关联工单<small>{scope || '全部分组'}</small>
              </h2>
              <p>本期匹配记录，最多展示最近 25 条。</p>
            </div>
            {evidence.map((c) => (
              <button key={c.id} className="cs-row" onClick={() => open(c.id)}>
                <span className="cs-split">
                  <b>
                    {c.order_no} · {c.bucket}
                  </b>
                  <Tag state={c.status} />
                </span>
                <span>{c.problem}</span>
                <small>{c.code || '待核对'}　查看工单 →</small>
              </button>
            ))}
            {!evidence.length && <p className="cs-pad">暂无匹配工单。</p>}
          </div>
        </div>
      )}
    </div>
  )
}
