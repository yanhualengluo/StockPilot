import { Care } from './Care'
import { useEffect, useState, useRef } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowLeftRight,
  Bell,
  BookOpen,
  Boxes,
  Box,
  ChevronRight,
  History as HistoryIcon,
  Layers3,
  LayoutDashboard,
  Menu,
  Plus,
  RefreshCw,
  Sparkles,
  X,
  Settings2,
} from 'lucide-react'
import { Dashboard } from './Overview'
import { Transfers, Policies, History } from './Pages'
import { Assistant, RecentSessions } from './Assistant'
import './style.css'
import './assistant.css'
import {
  streamAsk,
  type Progress,
  api,
  type Job,
  type Order,
  type Workspace,
  type Stock,
  time,
} from './model'

const menu = [
  { id: 'home', title: '库存总览', icon: LayoutDashboard },
  { id: 'inventory', title: '库存明细', icon: Boxes },
  { id: 'assistant', title: '智能助手', icon: Sparkles },
  { id: 'transfers', title: '调拨中心', icon: ArrowLeftRight },
  { id: 'policies', title: '制度知识库', icon: BookOpen },
  { id: 'history', title: '任务记录', icon: HistoryIcon },
]
type Dialog = { title: string; text: string; confirm: string; run: (key: string) => Promise<void> }
type Check = { name: string; detail: string; status: 'ok' | 'error'; ms: number }

function ServiceChecks() {
  const [items, setItems] = useState<Check[]>()
  const [failure, setFailure] = useState(false)
  const [reload, setReload] = useState(0)
  useEffect(() => {
    let live = true
    setItems(undefined)
    setFailure(false)
    api<Check[]>('runtime')
      .then((list) => {
        if (live) setItems(list)
      })
      .catch(() => {
        if (live) setFailure(true)
      })
    return () => {
      live = false
    }
  }, [reload])
  return (
    <section className="services">
      <div className="split">
        <b>服务检查</b>
        <button className="recheck" disabled={!items && !failure} onClick={() => setReload((x) => x + 1)}>
          <RefreshCw /> 重新检查
        </button>
      </div>
      <div aria-live="polite">
        {failure ? (
          <p>无法获取服务状态，请稍后重试</p>
        ) : !items ? (
          <p>正在检查已配置的服务…</p>
        ) : (
          items.map((x) => (
            <div key={x.name} className={'service-line ' + x.status}>
              <i aria-label={x.status === 'ok' ? '可连接' : '检查失败'} />
              <strong>{x.name}</strong>
              <span>{x.detail}</span>
              <small>{x.ms} ms</small>
            </div>
          ))
        )}
      </div>
    </section>
  )
}

function App() {
  const [data, setData] = useState<Workspace>(),
    [job, setJob] = useState<Job>(),
    [route, setRoute] = useState(location.hash.slice(1) || 'home')
  const [busy, setBusy] = useState(false),
    [notice, setNotice] = useState(''),
    [drawer, setDrawer] = useState(false),
    [auth, setAuth] = useState(''),
    [review, setReview] = useState('')
  const [modal, setModal] = useState(''),
    [dialog, setDialog] = useState<Dialog>(),
    [wh, setWh] = useState('HZ'),
    [sku, setSku] = useState('SKU-1001'),
    [qty, setQty] = useState('')
  const [screen, id] = route.split('/'),
    entry = menu.find((m) => m.id === screen) || menu[0]
  const current = useRef(0)
  const [pendingText, setPendingText] = useState(''),
    [steps, setSteps] = useState<Progress[]>([])
  const refresh = async () => {
    const d = await api<Workspace>('workspace')
    setData(d)
    return d
  }
  const alertError = (e: unknown) => setNotice(e instanceof Error ? e.message : '操作未完成')
  const go = (page: string) => {
    setDrawer(false)
    setModal('')
    location.hash = page
    setRoute(page)
    window.scrollTo(0, 0)
  }
  const open = (jobId: string) => go('assistant/' + jobId)
  const fresh = () => {
    setJob(undefined)
    go('assistant')
  }
  useEffect(() => {
    refresh().catch(alertError)
    const hash = () => setRoute(location.hash.slice(1) || 'home')
    const esc = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setDrawer(false)
        setModal('')
        setDialog(undefined)
        setReview('')
      }
    }
    window.addEventListener('hashchange', hash)
    window.addEventListener('keydown', esc)
    return () => {
      window.removeEventListener('hashchange', hash)
      window.removeEventListener('keydown', esc)
    }
  }, [])
  useEffect(() => {
    const idx = ++current.current
    if (!id) {
      if (!pendingText) setJob(undefined)
      return
    }
    api<Job>('tasks/' + id)
      .then((j) => {
        if (current.current === idx) setJob(j)
      })
      .catch(alertError)
  }, [id])
  useEffect(() => {
    if (notice && data) {
      const t = setTimeout(() => setNotice(''), 4500)
      return () => clearTimeout(t)
    }
  }, [notice, data])
  const ask = async (q: string, follow = false) => {
    if (!q.trim() || busy) return
    const prior = follow ? job : undefined
    if (!prior) setJob(undefined)
    setBusy(true)
    setPendingText(q)
    setSteps([])
    go('assistant')
    try {
      const result =
        prior?.status === 'clarify'
          ? await api<Job>('tasks/' + prior.id + '/clarify', { text: q })
          : await streamAsk(q, prior?.session, (x) =>
              setSteps((prev) =>
                prev.some((i) => i.id === x.id) ? prev.map((i) => (i.id === x.id ? x : i)) : [...prev, x],
              ),
            )
      if (location.hash === '#assistant') {
        setJob(result)
        open(result.id)
      }
      await refresh()
    } catch (e) {
      alertError(e)
      if (prior && location.hash === '#assistant') open(prior.id)
      await refresh().catch(alertError)
    } finally {
      setBusy(false)
      setPendingText('')
    }
  }
  const plan = (r: Stock) => ask('给' + r.warehouse + ' ' + r.sku + ' 生成调拨建议')
  const decide = (approve: boolean) => {
    if (!job) return
    const r = job.result
    const first = data?.config.oidc && (r.proposal?.qty || 0) >= data.config.threshold && !r.stage
    setDialog({
      title: approve ? (first ? '提交初审' : '审批并发货') : '驳回申请',
      text: approve
        ? r.answer + (first ? ' 初审后需另一位主管复核。' : ' 确认后将重新核对库存版本及制度。')
        : '驳回后不再执行本次调拨。',
      confirm: approve ? (first ? '通过初审' : '确认发货') : '确认驳回',
      run: async (key) => {
        const reply = await api<Job>(
          'tasks/' + job.id + '/decision',
          { approve, revision: r.revision },
          undefined,
          key,
        )
        setJob(reply)
        setNotice(reply.result.answer)
      },
    })
  }
  const receive = (o: Order) =>
    setDialog({
      title: '签收入库',
      text: '确认已收到 ' + o.sku + ' 共 ' + o.qty + ' 件？签收后会从在途转入可用库存。',
      confirm: '确认入库',
      run: async (key) => {
        await api('transfers/' + o.id + '/receive', {}, undefined, key)
        setNotice('已签收入库')
      },
    })
  async function confirm() {
    if (!dialog || busy) return
    setBusy(true)
    try {
      await dialog.run(review)
      setDialog(undefined)
      await refresh()
    } catch (e) {
      alertError(e)
      if (job) setJob(await api<Job>('tasks/' + job.id))
      await refresh()
    } finally {
      setReview('')
      setBusy(false)
    }
  }
  if (!data)
    return (
      <div className="boot">
        <section className="panel">
          <h2>
            <Layers3 /> StockPilot
          </h2>
          <p>{notice || '正在连接库存服务…'}</p>
          {notice && (
            <form
              onSubmit={(e) => {
                e.preventDefault()
                sessionStorage.setItem('sp-auth', auth)
                setNotice('')
                refresh().catch(alertError)
              }}
            >
              <input
                type="password"
                autoComplete="off"
                value={auth}
                placeholder="工作台访问密钥"
                onChange={(e) => setAuth(e.target.value)}
              />
              <button className="primary">连接工作台</button>
            </form>
          )}
        </section>
      </div>
    )
  const pending = data.tasks.filter((t) => t.status === 'approval').length
  const pill = data.config.model ? 'Qwen3 · vLLM' : '本地规则'
  return (
    <div className={'shell ' + (drawer ? 'expanded' : '')}>
      {drawer && <div className="shade" onClick={() => setDrawer(false)} />}
      <nav>
        <div className="brand">
          <div>
            <Layers3 />
          </div>
          StockPilot
        </div>
        <button className="create" onClick={() => setModal('create')}>
          <Plus />
          新建调拨
        </button>
        <button
          onClick={() => {
            location.hash = 'care'
          }}
        >
          <Box />
          售后工作台
        </button>
        {menu.map((m, i) => (
          <div key={m.id}>
            {(i === 0 || i === 4) && <div className="group">{i === 0 ? '业务工作台' : '管理与追溯'}</div>}
            <button onClick={() => go(m.id)} className={entry.id === m.id ? 'active' : ''}>
              <m.icon />
              {m.title}
              {i === 3 && pending > 0 && <small>{pending}</small>}
            </button>
          </div>
        ))}
        {entry.id === 'assistant' && <RecentSessions data={data} active={job?.session} open={open} />}
        <button className="connection" onClick={() => setModal('settings')}>
          <span className="dot" />{' '}
          <div>
            库存服务在线<small>{pill}</small>
          </div>
          <Settings2 />
        </button>
      </nav>
      <div className="content">
        {entry.id !== 'assistant' && (
          <header>
            <button className="mobile" onClick={() => setDrawer(true)} aria-label="菜单">
              <Menu />
            </button>
            <span>仓储管理</span>
            <ChevronRight />
            <b>{entry.title}</b>
            <i />
            <span className="demo">模拟数据</span>
            <button className="quick" onClick={fresh}>
              <Sparkles />
              智能问数
            </button>
            <button
              title="刷新数据"
              onClick={() =>
                refresh()
                  .then(() => setNotice('库存数据已刷新'))
                  .catch(alertError)
              }
            >
              <RefreshCw />
            </button>
            <button
              title="通知"
              onClick={() => {
                refresh().catch(alertError)
                setModal('notes')
              }}
            >
              <Bell />
              {!!data.notices.length && <i />}
            </button>
            <button className="avatar" title="运行配置" onClick={() => setModal('settings')}>
              SP
            </button>
          </header>
        )}
        <main className={entry.id === 'assistant' ? 'ai-main' : ''}>
          {['home', 'inventory'].includes(entry.id) && (
            <Dashboard key={entry.id} data={data} plan={plan} ask={ask} detail={entry.id === 'inventory'} />
          )}
          {entry.id === 'assistant' && (
            <Assistant
              showMenu={() => setDrawer(true)}
              showSettings={() => setModal('settings')}
              data={data}
              busy={!!pendingText && busy}
              pendingText={pendingText}
              steps={steps}
              job={job}
              fresh={fresh}
              open={open}
              ask={(q) => ask(q, true)}
              decide={decide}
              receive={receive}
            />
          )}
          {entry.id === 'transfers' && <Transfers data={data} open={open} receive={receive} ask={ask} />}
          {entry.id === 'policies' && <Policies data={data} ask={ask} />}
          {entry.id === 'history' && <History data={data} open={open} />}
        </main>
      </div>
      {(modal || dialog) && (
        <div className="shade center">
          <section role="dialog" aria-modal="true" className="panel modal">
            <div className="split">
              <h2>
                <span className="ico teal">
                  <Box />
                </span>
                {dialog?.title ||
                  ({ create: '新建调拨', settings: '运行配置', notes: '库存通知' } as Record<string, string>)[
                    modal
                  ]}
              </h2>
              <button
                aria-label="关闭"
                onClick={() => {
                  setModal('')
                  setDialog(undefined)
                  setReview('')
                }}
              >
                <X />
              </button>
            </div>
            {dialog ? (
              <form
                onSubmit={(e) => {
                  e.preventDefault()
                  confirm()
                }}
              >
                <p>{dialog.text}</p>
                {data.config.review && (
                  <input
                    required
                    placeholder={data.config.oidc ? '输入本次操作人的授权令牌' : '审批密钥'}
                    autoComplete="off"
                    type="password"
                    value={review}
                    onChange={(e) => setReview(e.target.value)}
                  />
                )}
                <button className="primary" disabled={busy}>
                  {dialog.confirm}
                </button>
              </form>
            ) : modal === 'settings' ? (
              <>
                <p>模拟库存 · {data.stock.length} 条仓库商品记录</p>
                <p>任务路由　{pill}</p>
                <p>
                  制度检索　
                  {data.config.search === 'hybrid'
                    ? 'BGE-M3 + ' +
                      (data.config.vector === 'milvus-server' ? 'Milvus Standalone' : 'Milvus Lite') +
                      ' + BM25 + 重排'
                    : 'BM25'}
                </p>

                <p>
                  审批　
                  {data.config.oidc
                    ? '岗位授权 · ' + data.config.threshold + ' 件起双审'
                    : data.config.review
                      ? '需要审批密钥'
                      : '本机单用户模式'}
                </p>
                <p>工作区　{data.config.tenant}</p>
                {data.config.wms && (
                  <>
                    <p>仓储同步　{data.config.backlog} 个事件等待回执</p>
                    <button
                      onClick={async () => {
                        try {
                          const report = await api<{ mismatches: number; rows: number }>('wms/reconciliation')
                          setNotice('核对 ' + report.rows + ' 条库存，差异 ' + report.mismatches + ' 条')
                        } catch (e) {
                          alertError(e)
                        }
                      }}
                    >
                      核对仓储台账
                    </button>
                    　
                  </>
                )}
                <ServiceChecks />
                <a href="/docs" target="_blank" rel="noreferrer">
                  查看接口文档 ↗
                </a>
              </>
            ) : modal === 'notes' ? (
              <>
                {data.notices.map((n) => (
                  <p key={n.event_id}>
                    {n.message}
                    <small>{time(n.created)}</small>
                  </p>
                ))}
                {!data.notices.length && <p>发货和签收后会在这里收到通知。</p>}
              </>
            ) : (
              <form
                onSubmit={(e) => {
                  e.preventDefault()
                  const preview =
                    (e.nativeEvent as SubmitEvent).submitter?.getAttribute('value') === 'preview'
                  const target = data.warehouses[wh] + ' ' + sku
                  const request = preview ? '采购前核查 ' + target : '给' + target + ' 申请调拨建议'
                  ask(request + (qty ? ' ' + qty + '件' : ''))
                }}
              >
                <p>采购前可先查看其他仓能补多少。核查不建申请，正式调拨须经人工审批。</p>
                <label>
                  目标仓库
                  <select value={wh} onChange={(e) => setWh(e.target.value)}>
                    {Object.entries(data.warehouses).map(([k, v]) => (
                      <option key={k} value={k}>
                        {v}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  调拨商品
                  <select value={sku} onChange={(e) => setSku(e.target.value)}>
                    {data.stock
                      .filter((s) => s.wh === wh)
                      .map((s) => (
                        <option key={s.sku} value={s.sku}>
                          {s.sku} · {s.product} · 缺口 {s.shortage} 件
                        </option>
                      ))}
                  </select>
                </label>
                <label>
                  申请数量
                  <input
                    type="number"
                    min={1}
                    max={1000000}
                    value={qty}
                    onChange={(e) => setQty(e.target.value)}
                    placeholder="留空时按实际缺口计算"
                  />
                </label>
                <button disabled={busy} type="submit" value="preview">
                  采购前核查
                </button>
                <button disabled={busy} className="primary" type="submit" value="apply">
                  <Sparkles />
                  生成调拨建议
                </button>
              </form>
            )}
          </section>
        </div>
      )}
      {notice && (
        <div role="status" className="toast">
          {notice}
        </div>
      )}
    </div>
  )
}
function WorkspaceRoot() {
  const [hash, setHash] = useState(location.hash)
  useEffect(() => {
    const listener = () => setHash(location.hash)
    window.addEventListener('hashchange', listener)
    return () => window.removeEventListener('hashchange', listener)
  }, [])
  return !hash || hash.startsWith('#care') ? <Care hash={hash} /> : <App />
}
createRoot(document.getElementById('root')!).render(<WorkspaceRoot />)
