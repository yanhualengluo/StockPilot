import { useState } from 'react'
import { ScanSearch } from 'lucide-react'
import type { Point, Result } from './Care'
import { api } from './model'

type Rates = { previous: Point; current: Point }
type Match = { label: string; current: number; previous: number }
type Investigation = {
  mode: 'direct' | 'rules' | 'model' | 'fallback'
  overall: Rates
  focus: string[]
  rates: Rates
  title: string
  next: string
  lead: (Match & { residual: Rates }) | null
  tickets: string[]
  steps: ({
    tool: string
    source: 'model' | 'rules' | 'constraint'
    label: string
  } & ({ rates?: Rates } | Match))[]
}
const modes = {
  direct: '直接核算',
  rules: '本地规则',
  model: '模型辅助',
  fallback: '模型不可用，已切换到规则',
}
const sources = {
  model: '模型选择',
  rules: '规则选择',
  constraint: '唯一可用项',
}

function comparison(rates: Rates) {
  const rate = (p: Point) =>
    p.value == null ? '无签收订单' : p.value.toFixed(2) + '%（' + p.n + '/' + p.d + '）'
  return '上期 ' + rate(rates.previous) + ' → 本期 ' + rate(rates.current)
}

export function CareInvestigation({ plan, bucket }: { plan: Result['plan']; bucket: string }) {
  const [result, setResult] = useState<Investigation>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const scope = [plan.category, plan.model, plan.warehouse, bucket].filter(Boolean).join(' · ')
  async function run() {
    setBusy(true)
    setResult(undefined)
    setError('')
    try {
      setResult(
        await api<Investigation>('care/analysis/investigate', {
          plan: { ...plan, metric: 'reported' },
          bucket: bucket || undefined,
        })
      )
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <section className="cs-investigation cs-card cs-pad" aria-label="缺件投诉调查">
      <div className="cs-split">
        <div>
          <h2>缺件投诉率排查</h2>
          <p>
            {plan.period === 'last_month' ? '上个自然月' : '近 ' + plan.days + ' 天'} ·{' '}
            {scope || '全部签收订单'}
            {!bucket && plan.order !== 'value' && '（不限涨跌）'}
            {' · 含未补发的投诉'}
          </p>
        </div>
        <button onClick={run} disabled={busy}>
          <ScanSearch />
          {busy ? '正在核查…' : result ? '重新调查' : '调查缺件投诉'}
        </button>
      </div>
      {error && (
        <p className="cs-error" role="alert">
          {error}
        </p>
      )}
      <div aria-live="polite">
        {result && (
          <div className="cs-findings">
            <div className="cs-flex">
              <strong>{result.title}</strong>
              <span className="cs-tag">{modes[result.mode]}</span>
            </div>
            <p>投诉率　{comparison(result.overall)}</p>
            {!!result.focus.length && (
              <p>
                重点核查　{result.focus.join(' · ')}　{comparison(result.rates)}
              </p>
            )}
            {result.lead && (
              <div>
                {result.lead.label}，上期 {result.lead.previous} 单，本期 {result.lead.current} 单。
              </div>
            )}
            <div>{result.next}</div>
            {!!result.tickets.length && (
              <div className="cs-flex">
                <small>核对工单</small>
                {result.tickets.map((id) => (
                  <a key={id} href={'#care/' + id}>
                    {id}
                  </a>
                ))}
              </div>
            )}
            {!!result.steps.length && (
              <details>
                <summary>查看调查过程（{result.steps.length} 步）</summary>
                <ol>
                  {result.steps.map((step) => (
                    <li key={step.tool}>
                      <b>{step.tool}</b>　{step.label}
                      <small>
                        {sources[step.source]}
                        {'current' in step
                          ? ' · 上期 ' + step.previous + ' 单 → 本期 ' + step.current + ' 单'
                          : step.rates && ' · ' + comparison(step.rates)}
                      </small>
                    </li>
                  ))}
                </ol>
                {result.lead && (
                  <p>
                    两期分别扣除匹配的投诉订单，签收订单总数不变。
                    {comparison(result.lead.residual)}
                  </p>
                )}
                <small>按签收订单去重。近期投诉记录仍可能变化，补发记录不能证明漏装。</small>
              </details>
            )}
          </div>
        )}
      </div>
    </section>
  )
}
