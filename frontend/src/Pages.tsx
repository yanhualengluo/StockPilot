import { useState } from 'react'
import { Replenishment } from './Replenishment'
import {
  CircleCheck,
  ChevronRight,
  FileText,
  Sparkles,
  Truck,
  BookOpen,
  Search,
  ClipboardCheck,
} from 'lucide-react'
import { type Workspace, type Clause, type Order, names, time } from './model'
function Book({ clause: c }: { clause: Clause }) {
  return (
    <div className="clause">
      <b>{c.title}</b>
      <span>{c.id}</span>
      <p>{c.text}</p>
    </div>
  )
}
export function Transfers({
  data,
  ask,
  open,
  receive,
}: {
  data: Workspace
  open: (id: string) => void
  ask: (q: string) => void
  receive: (o: Order) => void
}) {
  const pending = data.tasks.filter((t) => ['approval', 'clarify', 'rejected', 'blocked'].includes(t.status))
  const [showEstimate, setShowEstimate] = useState(false)
  const [filter, setFilter] = useState('')
  const orders = data.orders.filter((o) => !filter || filter === o.status)
  return (
    <>
      <div className="head">
        <div>
          <h1>调拨中心</h1>
          <p>审核库存建议，跟踪发货和在途签收</p>
        </div>
        <button className="primary" aria-expanded={showEstimate} onClick={() => setShowEstimate(!showEstimate)}>
          <Truck />{showEstimate ? '收起试算' : '限时补货试算'}
        </button>
      </div>
      {showEstimate && <Replenishment data={data} ask={ask} key={JSON.stringify(data.stock)} />}
      <section className="panel">
        <h2>
          <ClipboardCheck />
          调拨申请
        </h2>
        {pending.length ? (
          pending.map((t) => (
            <button className="task" key={t.id} onClick={() => open(t.id)}>
              <span className={'pill ' + (t.status === 'approval' ? 'warning' : 'blue')}>
                {names[t.status]}
              </span>
              <div>
                {t.question}
                <small>{t.answer}</small>
              </div>
              <small>{time(t.updated)}</small>
              <ChevronRight />
            </button>
          ))
        ) : (
          <div className="empty">
            <CircleCheck />
            <p>暂无待处理申请。可从库存总览的缺货排行发起调拨。</p>
          </div>
        )}
      </section>
      <section className="panel">
        <div className="split wrap">
          <h2>
            <Truck />
            调拨单
          </h2>
          <div className="tabs">
            {['', 'in_transit', 'received'].map((k) => (
              <button key={k} onClick={() => setFilter(k)} className={filter === k ? 'chosen' : ''}>
                {names[k] || '全部'}
              </button>
            ))}
          </div>
        </div>
        {orders.length ? (
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  {['调拨单号', '商品', '仓库路线', '件数', '发货时间', '状态', '操作'].map((k) => (
                    <th key={k}>{k}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {orders.map((o) => (
                  <tr key={o.id}>
                    <td>
                      <button className="link" onClick={() => open(o.task)}>
                        {o.id}
                      </button>
                    </td>
                    <td>{o.sku}</td>
                    <td>
                      {data.warehouses[o.source]} → {data.warehouses[o.target]}
                    </td>
                    <td>{o.qty}</td>
                    <td>{time(o.created)}</td>
                    <td>
                      <span className="pill ok">{names[o.status]}</span>
                    </td>
                    <td>
                      {o.status === 'in_transit' ? (
                        <button className="link" onClick={() => receive(o)}>
                          确认签收
                        </button>
                      ) : (
                        time(o.received!)
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="empty">暂无符合条件的调拨单</div>
        )}
      </section>
    </>
  )
}
export function Policies({ data, ask }: { data: Workspace; ask: (q: string) => void }) {
  const [v, setV] = useState(data.books.length - 1),
    [q, setQ] = useState('')
  const docs = data.books[v],
    head = docs[0]
  const active = head.start <= data.today && (!head.end || data.today < head.end)
  const filtered = docs.filter((d) => (d.title + d.text + d.id).includes(q))
  return (
    <>
      <div className="head">
        <div>
          <h1>制度知识库</h1>
          <p>按生效日期查阅模拟制度，调拨建议始终引用现行版本</p>
        </div>
        <label className="search">
          <Search />
          <input
            type="search"
            placeholder="搜索标题或条文"
            value={q}
            onChange={(e) => setQ(e.target.value)}
          />
        </label>
      </div>
      <section className="panel">
        <div className="split wrap">
          <h2>
            <BookOpen />
            SP-01 · 跨仓调拨管理制度
          </h2>
          <div className="tabs">
            {data.books.map((b, i) => (
              <button key={i} onClick={() => setV(i)} className={i === v ? 'chosen' : ''}>
                v{b[0].version}
              </button>
            ))}
          </div>
        </div>
        <p>
          {head.start} 生效 · {head.end ? head.end + ' 起失效' : '长期有效'}　
          <span className="pill teal">{active ? '生效中' : '历史版本'}</span>
        </p>
        {filtered.map((c) => (
          <Book clause={c} key={c.id} />
        ))}
        {!filtered.length && <p>未找到匹配条款</p>}
        <button className="primary" onClick={() => ask(head.start + ' 的调拨上限是多少？')}>
          <Sparkles />
          询问此版本调拨上限
        </button>
      </section>
    </>
  )
}
export function History({ data, open }: { data: Workspace; open: (id: string) => void }) {
  const [q, setQ] = useState('')
  const rows = data.tasks.filter((t) => t.question.toLowerCase().includes(q.toLowerCase()))
  return (
    <>
      <div className="head">
        <div>
          <h1>任务记录</h1>
          <p>查看最近 100 条任务与尚未处理的申请</p>
        </div>
        <label className="search">
          <Search />
          <input type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="按问题搜索" />
        </label>
      </div>
      <section className="panel">
        {rows.map((t) => (
          <button className="task" key={t.id} onClick={() => open(t.id)}>
            <FileText />
            <div>
              {t.question}
              <small>{t.answer}</small>
            </div>
            <span className="pill teal">{names[t.status]}</span>
            <small>{time(t.updated)}</small>
            <ChevronRight />
          </button>
        ))}
        {!rows.length && <div className="empty">暂无任务记录</div>}
      </section>
    </>
  )
}
