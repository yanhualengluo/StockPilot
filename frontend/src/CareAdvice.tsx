import { useState } from 'react'
import { Route } from 'lucide-react'
import { api } from './model'

type Advice = {
  source: 'adapter' | 'export' | 'unavailable'
  steps: string[]
  recommendation: string
  reason: string
  blocked: boolean
}
type Props = {
  id: string
  revision: number
  code: string
  count: number
  limit: number
  category: string
}

export function CareAdvice({ id, revision, code, count, limit, category }: Props) {
  const [result, show] = useState<Advice>()
  const [busy, pending] = useState(false)
  const [error, fail] = useState('')
  const hint = !code
    ? '选定配件后可核对补发条件'
    : !Number.isInteger(count) || count < 1 || count > limit
      ? '请核实累计数量'
      : count > 2 || !['衣柜', '柜体', '书桌'].includes(category)
        ? '仅支持衣柜、柜体或书桌累计申报 1 至 2 件'
        : ''
  async function check() {
    pending(true)
    fail('')
    show(undefined)
    try {
      show(await api<Advice>(`care/cases/${id}/advice`, { revision, code, claimed: count }))
    } catch (e) {
      fail(e instanceof Error ? e.message : '暂时无法获取建议')
    } finally {
      pending(false)
    }
  }
  return (
    <section className="cs-block cs-advice" aria-label="RL 处理建议">
      <div className="cs-split">
        <div className="cs-flex">
          <Route size={17} />
          <b>RL 处理建议</b>
          <small>{hint || `${code} · ${count} 件`}</small>
        </div>
        {!hint && (
          <button type="button" disabled={busy} onClick={check}>
            {busy ? '核对中…' : result ? '重新核对' : '查看建议'}
          </button>
        )}
      </div>
      <div aria-live="polite">
        {error && <p>{error}</p>}
        {result && (
          <>
            <p>
              <strong className={result.blocked ? 'cs-denied' : ''}>{result.recommendation}</strong>{' '}
              {result.reason}
            </p>
            {result.steps.length > 0 && <div className="cs-path">{result.steps.join(' → ')}</div>}
            <small>
              {result.source === 'adapter' && 'GRPO 本地推理 · '}
              {result.source === 'export' && 'GRPO 导出策略 · '}
              只读核对，不提交申请或扣减库存
            </small>
          </>
        )}
      </div>
    </section>
  )
}
