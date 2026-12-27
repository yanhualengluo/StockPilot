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
  const [rl, showRL] = useState<Advice>()
  const [rules, showRules] = useState<Advice>()
  const [busy, pending] = useState(false)
  const [error, fail] = useState('')
  const hint = !code
    ? '选定配件后可核对补发条件'
    : !Number.isInteger(count) || count < 1 || count > limit
      ? '请核实累计数量'
      : ''
  const supportsRL = count <= 2 && ['衣柜', '柜体', '书桌'].includes(category)
  async function check(strategy: 'grpo' | 'rules') {
    pending(true)
    fail('')
    showRules(undefined)
    if (strategy === 'grpo') showRL(undefined)
    try {
      const path = 'care/cases/' + id + '/advice' + (strategy === 'rules' ? '?strategy=rules' : '')
      const advice = await api<Advice>(path, { revision, code, claimed: count })
      if (strategy === 'grpo') showRL(advice)
      else showRules(advice)
    } catch (e) {
      showRL(undefined)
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
          <b>{supportsRL ? 'RL 处理建议' : '补发核查'}</b>
          <small>{hint || code + ' · ' + count + ' 件'}</small>
        </div>
        {!hint && (
          <div className="cs-flex">
            {rl && !rules && (
              <button type="button" disabled={busy} onClick={() => check('rules')}>
                对照规则
              </button>
            )}
            <button type="button" disabled={busy} onClick={() => check(supportsRL ? 'grpo' : 'rules')}>
              {busy ? '核对中…' : rl || rules ? '重新核对' : supportsRL ? '查看建议' : '按规则核查'}
            </button>
          </div>
        )}
      </div>
      <div aria-live="polite">
        {error && <p>{error}</p>}
        {!hint && !supportsRL && <small>RL 仅支持衣柜、柜体或书桌累计申报 1 至 2 件。</small>}
        {rl && (
          <>
            <p>
              <strong className={rl.blocked ? 'cs-denied' : ''}>{rl.recommendation}</strong> {rl.reason}
            </p>
            {rl.steps.length > 0 && <div className="cs-path">{rl.steps.join(' → ')}</div>}
            <small>
              {rl.source === 'adapter' && 'GRPO 本地推理 · '}
              {rl.source === 'export' && 'GRPO 导出策略 · '}
              只读建议，补发仍需人工审批
            </small>
          </>
        )}
        {rules && (
          <>
            <p>
              <strong>
                {rl ? '规则对照' : '规则核查'} · {rules.recommendation}
              </strong>{' '}
              {rules.reason}
            </p>
            <small>只读核查，提交时重新校验。</small>
          </>
        )}
      </div>
    </section>
  )
}
