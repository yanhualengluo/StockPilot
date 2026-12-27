import { useState } from 'react'
import { Route } from 'lucide-react'
import { api } from './model'

type Advice = {
  source: 'rules' | 'adapter' | 'export' | 'unavailable'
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
  const [comparison, compare] = useState<Advice>()
  const [busy, pending] = useState(false)
  const [error, fail] = useState('')
  const hint = !code
    ? '选定配件后可核对补发条件'
    : !Number.isInteger(count) || count < 1 || count > limit
      ? '请核实累计数量'
      : ''
  const supportsRL = count <= 2 && ['衣柜', '柜体', '书桌'].includes(category)
  async function check(rl = false) {
    pending(true)
    fail('')
    compare(undefined)
    if (!rl) show(undefined)
    try {
      const path = 'care/cases/' + id + '/advice' + (rl ? '?strategy=grpo' : '')
      const advice = await api<Advice>(path, { revision, code, claimed: count })
      if (rl) compare(advice)
      else show(advice)
    } catch (e) {
      show(undefined)
      fail(e instanceof Error ? e.message : '暂时无法获取建议')
    } finally {
      pending(false)
    }
  }
  return (
    <section className="cs-block cs-advice" aria-label="补发核查">
      <div className="cs-split">
        <div className="cs-flex">
          <Route size={17} />
          <b>补发核查</b>
          <small>{hint || code + ' · ' + count + ' 件'}</small>
        </div>
        {!hint && (
          <div className="cs-flex">
            {result && supportsRL && !comparison && (
              <button type="button" disabled={busy} onClick={() => check(true)}>
                对照 RL
              </button>
            )}
            <button type="button" disabled={busy} onClick={() => check()}>
              {busy ? '核对中…' : result ? '重新核对' : '查看建议'}
            </button>
          </div>
        )}
      </div>
      <div aria-live="polite">
        {error && <p>{error}</p>}
        {result && (
          <>
            <p>
              <strong>{result.recommendation}</strong> {result.reason}
            </p>
            <small>按审批规则预览，提交时重新核查。此处不扣减库存。</small>
          </>
        )}
        {comparison && (
          <>
            <p>
              <strong className={comparison.blocked ? 'cs-denied' : ''}>
                RL 对照 · {comparison.recommendation}
              </strong>
              {comparison.reason}
            </p>
            {comparison.steps.length > 0 && <div className="cs-path">{comparison.steps.join(' → ')}</div>}
            <small>
              {comparison.source === 'adapter' && 'GRPO 本地推理 · '}
              {comparison.source === 'export' && 'GRPO 导出策略 · '}
              仅供比较，不参与审批
            </small>
          </>
        )}
      </div>
    </section>
  )
}
