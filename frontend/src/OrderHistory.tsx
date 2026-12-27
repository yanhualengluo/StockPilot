import { useEffect, useState } from 'react'
import { CalendarRange, PackageCheck, Truck } from 'lucide-react'
import { api } from './model'

type Overview = {
  orders: number
  items: number
  delivered: number
  furniture: number
  start: string
  finish: string
  categories: { category: string; orders: number; dated: number; late: number }[]
}
type Delivery = {
  ref: string
  purchased: string
  carrier?: string
  delivered: string
  expected: string
  delay: number
}
const category: Record<string, string> = {
  furniture_decor: '家具装饰',
  office_furniture: '办公家具',
  furniture_bedroom: '卧室家具',
  furniture_living_room: '客厅家具',
  furniture_mattress_and_upholstery: '床垫与软包',
  kitchen_dining_laundry_garden_furniture: '厨房、餐厅与花园家具',
}
function date(s?: string) {
  return s?.slice(0, 10) || '未记录'
}

export function OrderHistory() {
  const [overview, setOverview] = useState<Overview>(),
    [rows, setRows] = useState<Delivery[]>([]),
    [scope, choose] = useState(''),
    [index, select] = useState(0),
    [error, fail] = useState(''),
    [arrival, setArrival] = useState(false)
  useEffect(() => {
    api<Overview>('care/history')
      .then((v) => {
        setOverview(v)
        choose(v.categories?.[0]?.category || '')
      })
      .catch((e) => fail(e.message))
  }, [])
  useEffect(() => {
    if (!scope) return
    let mounted = true
    fail('')
    setRows([])
    select(0)
    setArrival(false)
    api<Delivery[]>('care/history/' + scope)
      .then((v) => {
        if (mounted) setRows(v)
      })
      .catch((e) => {
        if (mounted) fail(e.message)
      })
    return () => {
      mounted = false
    }
  }, [scope])
  const row = rows[index]
  if (error)
    return (
      <div role="alert" className="cs-error">
        {error}
      </div>
    )
  if (!overview) return <p>正在读取订单时间线…</p>
  if (!overview.orders)
    return (
      <div className="cs-card cs-pad">
        <h2>暂无历史订单</h2>
        <p>将 CARE_OLIST_DIR 指向 Olist 原始 CSV 目录，重新启动后可在此查看订单时间线。</p>
      </div>
    )
  return (
    <div className="cs-history-panel">
      <div className="cs-card cs-pad cs-brief">
        {[
          ['订单总数', overview.orders],
          ['商品明细', overview.items],
          ['已签收订单', overview.delivered],
          ['含家具的订单', overview.furniture],
        ].map(([k, v]) => (
          <div key={k}>
            <small>{k}</small>
            <strong>{v.toLocaleString('zh-CN')}</strong>
          </div>
        ))}
      </div>
      <div className="cs-report">
        <div className="cs-card cs-pad">
          <div className="cs-split">
            <h2>
              <CalendarRange />
              家具配送
            </h2>
            <small>
              {overview.start} — {overview.finish}
            </small>
          </div>
          <p>按品类去重，跨品类订单可重复出现。实际签收日晚于预计日期记为延迟。</p>
          <div className="cs-rank">
            <div>品类</div>
            <div>已签收</div>
            <div>有时间记录</div>
            <div>延迟订单</div>
          </div>
          {overview.categories.map((c) => (
            <button
              className={'cs-rank ' + (scope === c.category ? 'chosen' : '')}
              key={c.category}
              onClick={() => choose(c.category)}
            >
              <b>{category[c.category]}</b>
              <span>{c.orders.toLocaleString('zh-CN')}</span>
              <span>{c.dated.toLocaleString('zh-CN')}</span>
              <span>
                {c.late} 单<small>{c.dated ? ((c.late * 100) / c.dated).toFixed(2) + '%' : '—'}</small>
              </span>
            </button>
          ))}
          <div className="cs-explain">
            Olist 提供订单、商品和配送时间。没有分箱清单与补发记录，历史数据单独存放，不参与售后补发率计算。
          </div>
        </div>
        <div className="cs-card cs-pad">
          <h2>
            <Truck />
            订单时间线
          </h2>
          <p>{category[scope]} · 取近期订单中的延迟与准时样例</p>
          {row && (
            <>
              <select
                aria-label="选择历史订单"
                value={index}
                onChange={(e) => {
                  select(+e.target.value)
                  setArrival(false)
                }}
              >
                {rows.map((r, i) => (
                  <option key={r.ref} value={i}>
                    {r.ref} · {r.delay > 0 ? '晚到 ' + r.delay + ' 天' : '按时到货'}
                  </option>
                ))}
              </select>
              {[
                ['客户下单', row.purchased],
                ['交给承运商', row.carrier],
                ['预计到达', row.expected],
                ['实际签收', row.delivered],
              ].map(([key, value]) => (
                <div className="cs-split cs-log" key={key}>
                  <span>{key}</span>
                  <b>{date(value)}</b>
                </div>
              ))}
              <div className="cs-product">
                <h2>
                  <PackageCheck />
                  仿真分箱核查
                </h2>
                <p>假设客户已收到 A 箱，缺少的连接扣随 B 箱到达。B 箱沿用真实订单签收日。</p>
                <div className="cs-switch">
                  <button aria-pressed={!arrival} onClick={() => setArrival(false)}>
                    预计到达日
                  </button>
                  <button aria-pressed={arrival} onClick={() => setArrival(true)}>
                    实际签收日
                  </button>
                </div>
                <b role="status">
                  {!arrival && row.delay > 0
                    ? 'B 箱仍在运输，先跟踪运单，暂停补发。'
                    : '两箱已到，向客户核对配件和实收数量。'}
                </b>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
