import { useState, type FormEvent } from 'react'
import { Clock3, Download } from 'lucide-react'
import { api, exportCSV, type Workspace } from './model'

type Result = {
  sku: string
  target: string
  deadline: number
  due: string
  policy: string
  limit: number
  buffer: number
  shortage: number
  gap: number
  inbound: number
  unverified: number
  allocated: number
  uncovered: number
  single: number
  single_source: string | null
  sources: {
    wh: string
    warehouse: string
    available: number
    safety: number
    hours: number | null
    qty: number
    capacity: number
    reason: string
  }[]
}

function template() {
  exportCSV('限时补货模板', [
    ['方向', 'SKU', '仓库', '区域', '可用', '安全库存', '在途', '到货小时'],
    ['调入', 'AX-01', '杭州仓', '华东', 18, 120, 0, ''],
    ['调出', 'AX-01', '上海仓', '华东', 282, 120, 0, 30],
    ['调出', 'AX-01', '广州仓', '华南', 180, 120, 0, 12],
    ['调出', 'AX-01', '北京仓', '华北', 177, 120, 0, 24],
  ])
}

function dueDate(r: Result) {
  return new Date(r.due).toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai', hour12: false }) + ' 北京时间'
}

function download(r: Result) {
  exportCSV('限时补货试算', [
    [
      '试算单',
      'SKU',
      '调入仓',
      '期限小时',
      '截止时间',
      '调出仓',
      '到货小时',
      '可用',
      '安全库存',
      '缓冲',
      '单笔上限',
      '建议件数',
      '原因',
      '预计按期在途',
      '未计入按期的在途',
      '调拨后预计仍缺',
      '规则版本',
    ],
    ...r.sources.map((s) => [
      '待核实，未审批',
      r.sku,
      r.target,
      r.deadline,
      dueDate(r),
      s.warehouse,
      s.hours ?? '',
      s.available,
      s.safety,
      r.buffer,
      r.limit,
      s.qty,
      s.reason,
      r.inbound,
      r.unverified,
      r.uncovered,
      r.policy,
    ]),
  ])
}

type Props = { data: Workspace; ask: (q: string) => void }

export function Replenishment({ data, ask }: Props) {
  const [external, setExternal] = useState(false)
  const targets = data.stock.filter((r) => r.available < r.safety)
  const [selection, setSelection] = useState('')
  const dest = targets.find((r) => r.wh + r.sku === selection) || targets[0]
  const [result, setResult] = useState<Result>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const clear = () => {
    setResult(undefined)
    setError('')
  }
  const first = result?.sources.find((r) => r.qty > 0)

  async function calculate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const values = new FormData(event.currentTarget)
    const deadline = Number(values.get('deadline'))
    clear()
    setBusy(true)
    try {
      if (external) {
        const file = values.get('sheet') as File
        if (!file.size || file.size > 65536) throw Error('请选择非空的 UTF-8 CSV 文件，最大 64 KB。')
        const sheet = await file.text()
        if (sheet.includes('\uFFFD')) throw Error('请将文件另存为 UTF-8 CSV。')
        setResult(await api<Result>('replenishment', { deadline, sheet }))
      } else {
        const hours: Record<string, number> = {}
        for (const wh of Object.keys(data.warehouses)) {
          const eta = values.get(wh)
          if (eta) hours[wh] = Number(eta)
        }
        setResult(await api<Result>('replenishment', { sku: dest.sku, target: dest.wh, hours, deadline }))
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : '试算失败，请重试。')
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="panel replenishment">
      <div className="split wrap">
        <h2>
          <Clock3 />
          限时补货试算
        </h2>
        <div className="tabs">
          {['工作台库存', '自有 CSV'].map((mode, i) => (
            <button
              className={external === !!i ? 'chosen' : ''}
              disabled={busy}
              key={mode}
              onClick={() => {
                clear()
                setExternal(!!i)
              }}
            >
              {mode}
            </button>
          ))}
        </div>
      </div>
      <form onSubmit={calculate} onChange={clear}>
        <fieldset disabled={busy}>
          <div className="estimate-target">
            {external ? (
              <label>
                单个 SKU 的库存表
                <input type="file" name="sheet" accept=".csv" required />
              </label>
            ) : (
              <label>
                调入仓与商品
                <select value={dest ? dest.wh + dest.sku : ''} onChange={(e) => setSelection(e.target.value)}>
                  {!dest && <option value="">当前无低于安全库存的商品</option>}
                  {targets.map((r) => (
                    <option key={r.wh + r.sku} value={r.wh + r.sku}>
                      {r.warehouse} · {r.sku} {r.product} · 账面缺 {r.shortage} 件
                    </option>
                  ))}
                </select>
              </label>
            )}
            <label>
              到货期限（小时）
              <input name="deadline" type="number" required defaultValue={24} min={1} max={9999} />
            </label>
          </div>
          {external ? (
            <div className="row wrap">
              <button type="button" onClick={template}>
                <Download />
                下载 CSV 模板
              </button>
              <small>替换示例行，仅保留一个调入仓。文件发送至工作台服务试算，不写入库存、不创建申请。</small>
            </div>
          ) : (
            dest && (
              <div className="estimate-hours" key={dest.wh + dest.sku}>
                {data.stock
                  .filter((r) => r.sku === dest.sku && (r.wh !== dest.wh || r.incoming > 0))
                  .map((r) => (
                    <label key={r.wh}>
                      {r.warehouse}
                      {r.wh === dest.wh ? ' · 在途 ' + r.incoming + ' 件' : ' · 可用 ' + r.available + ' 件'}
                      <input
                        aria-label={r.warehouse + '到货小时'}
                        type="number"
                        name={r.wh}
                        min={0}
                        max={9999}
                        placeholder="到货小时"
                      />
                    </label>
                  ))}
              </div>
            )
          )}
          <p>
            填从现在到入库的总小时数，含审批、备货和运输，向上取整。调入仓填全部在途货物最晚到达的小时数。留空不计入按期到货。
          </p>
          <button className="primary" type="submit" disabled={!external && !dest}>
            {busy ? '试算中…' : '计算按期补货量'}
          </button>
        </fieldset>
      </form>
      {error && <p role="alert">{error}</p>}
      {result && (
        <div className="estimate-report" aria-live="polite">
          <div className="split wrap">
            <strong>
              {result.target} · {result.sku} · {result.deadline} 小时内
            </strong>
            <button onClick={() => download(result)}>
              <Download />
              导出试算单
            </button>
          </div>
          <small>到货截止 {dueDate(result)}</small>
          <div className="estimate-summary">
            <span>
              预计缺口<b>{result.gap} 件</b>
            </span>
            <span>
              建议调拨<b>{result.allocated} 件</b>
            </span>
            <span>
              预计仍缺<b className={result.uncovered ? 'short' : ''}>{result.uncovered} 件</b>
            </span>
          </div>
          {result.single_source && (
            <p>
              原单仓建议选 {result.single_source}，按以上时效可计入 {result.single} 件。多仓方案可计入{' '}
              {result.allocated} 件。
            </p>
          )}
          <p>
            预计按期在途 {result.inbound} 件。账面可申请 {result.shortage} 件，每仓限一笔，单笔最多{' '}
            {result.limit} 件，另留 {result.buffer} 件缓冲。
          </p>
          {!!result.unverified && (
            <p className="short">
              另有 {result.unverified} 件在途可能赶不上，请核实或催运，已从可申请数量中扣除。
            </p>
          )}
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  {['调出仓', '到货时间', '可调余量', '建议调出', '依据'].map((v) => (
                    <th key={v}>{v}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {result.sources.map((s) => (
                  <tr key={s.wh}>
                    <td>{s.warehouse}</td>
                    <td>{s.hours === null ? '待核实' : s.hours + ' 小时'}</td>
                    <td>{s.capacity}</td>
                    <td>
                      <b>{s.qty} 件</b>
                    </td>
                    <td>{s.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {result.uncovered > 0 && <p>请核对剩余运力或安排采购，避免重复计算在途货物。</p>}
          {!external && first && (
            <div className="row wrap">
              <button
                className="primary"
                onClick={() =>
                  ask(
                    '从' +
                      first.warehouse +
                      '调拨 ' +
                      result.sku +
                      ' ' +
                      first.qty +
                      ' 件到' +
                      result.target +
                      '（试算预计 ' +
                      first.hours +
                      ' 小时，要求 ' +
                      dueDate(result) +
                      ' 前入库，审批时请复核时效）',
                  )
                }
              >
                生成首笔建议 · {first.warehouse} {first.qty} 件
              </button>
              <small>逐笔审批。发货前复核时效，发货后按最新库存重新试算。</small>
            </div>
          )}
        </div>
      )}
    </section>
  )
}
