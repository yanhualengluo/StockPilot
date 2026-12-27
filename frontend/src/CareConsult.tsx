import { useEffect, useRef, useState } from 'react'
import { ArrowRight, BookOpen, Camera, CornerDownLeft, RotateCcw } from 'lucide-react'
import { api, makeId } from './model'

type Evidence = {
  model: string
  edition: string
  source: string
  page: number
  section: string
  title: string
  body: string
}
export type Followup = {
  ref: string
  key: string
  stage: 'waiting' | 'review' | 'failed'
  boxes: string[]
  turn: number
}
export type ResponseItem = {
  query: string
  message: string
  answer: string
  status: string
  issue?: 'missing' | 'wrong'
  code?: string
  citation?: Evidence
  packing?: string
  mode: string
  steps: {
    tool: string
    source?: string
    ms: number
    retrieval?: string
    code?: string
    documents?: string[]
  }[]
  intent?: string
  trace?: string
  followup?: Pick<Followup, 'boxes' | 'stage'> & { issue?: string }
  usage: { calls: number; prompt_tokens?: number; completion_tokens?: number; fallback?: string }
  ms: number
  arrival: boolean
}
type History = { history: ResponseItem[]; turn: number }
type Props = {
  followups: Followup[]
  order: string
  vision: boolean
  example: string
  busy: boolean
  run: (fn: () => Promise<void>) => Promise<void>
  transfer: (item: ResponseItem, key: string, turn: number) => void
}
const states: Record<string, string> = {
  resolved: '跟进结束',
  guide: '排查建议',
  clarify: '待补充',
  policy: '补发政策',
  logistics: '包裹进度',
  waiting: '等待到货',
  candidate: '待核实配件',
  manual: '转人工核实',
}
const source: Record<string, string> = { model: '模型选择', rules: '规则选择', constraint: '必查' }
const fallback: Record<string, string> = {
  timeout: '模型响应超时',
  provider: '模型服务或返回格式异常',
  invalid: '已拦截越界操作',
  budget: '已用完推理预算',
}
const intents: Record<string, string> = {
  correct: '已按更正重新匹配',
  detail: '已补充配件信息',
  aside: '已保留之前的配件问题',
  arrival: '签收后重新核查',
  confirm: '客户确认仍有缺件',
  measurement: '按实测信息核对',
}
export function ConsultationResult({ item }: { item: ResponseItem }) {
  const d = item.citation
  return (
    <article className="cs-diagnosis">
      <div className="cs-split">
        <b>{states[item.status]}</b>
        <small>
          {item.mode === 'model' && !item.usage.calls
            ? '直接核查'
            : item.mode === 'model'
              ? '模型辅助'
              : item.mode === 'rules'
                ? '本地规则'
                : '模型异常 · 规则回退'}
        </small>
      </div>
      {item.packing && <p>{item.packing}</p>}
      <p>{item.answer}</p>
      {item.intent && intents[item.intent] && <small>{intents[item.intent]}</small>}
      {d && (
        <details className="cs-citation">
          <summary>
            <BookOpen size={15} /> {d.model} · {d.edition}　{d.source}　第 {d.page} 页 · {d.section}
          </summary>
          <b>{d.title}</b>
          <blockquote>{d.body}</blockquote>
        </details>
      )}
      <details className="cs-trace">
        <summary>
          核查过程 · {item.steps.length} 次查询 · {Math.round(item.ms)} ms
        </summary>
        {item.steps.map((s, i) => (
          <div key={i}>
            <span>
              {i + 1}　{s.tool} {s.retrieval || s.code}　{s.source && source[s.source]}　{Math.round(s.ms)} ms
            </span>
            {s.documents?.map((id) => (
              <small key={id}>{id}</small>
            ))}
          </div>
        ))}
        <small>
          模型调用 {item.usage.calls} 次　输入 {item.usage.prompt_tokens || 0} / 输出{' '}
          {item.usage.completion_tokens || 0} tokens
          {item.usage.fallback && ' · ' + fallback[item.usage.fallback]}
          {item.trace && ' · 追踪编号 ' + item.trace}
        </small>
      </details>
    </article>
  )
}

export function CareConsult({ order, vision, example, busy, run, transfer, followups }: Props) {
  const store = 'care-session-' + order
  const [key, setKey] = useState(() => sessionStorage.getItem(store) || makeId())
  const [chat, show] = useState<History>({ turn: 0, history: [] })
  const [draft, write] = useState('')
  const [error, fail] = useState('')
  const [reading, setReading] = useState(false)
  const [photo, observe] = useState('')
  const file = useRef<HTMLInputElement>(null)
  const path = 'care/lines/' + order + '/consult/' + key
  const last = chat.history.at(-1)
  const task = followups.find((item) => item.ref === order && item.key === key)
  const waiting = last?.status === 'waiting' && !last.followup
  useEffect(() => {
    let live = true
    async function reload() {
      try {
        const value = await api<History>(path)
        if (live) {
          show((old) => (value.turn >= old.turn ? value : old))
          fail('')
        }
      } catch (e) {
        if (live) fail((e as Error).message)
      }
    }
    if (sessionStorage.getItem(store) && !busy) reload()
    const timer = waiting && !busy ? window.setInterval(reload, 4000) : undefined
    return () => {
      live = false
      window.clearInterval(timer)
    }
  }, [path, waiting, busy, task?.turn])
  function ask(message = draft) {
    run(async () => {
      sessionStorage.setItem(store, key)
      show(await api<History>(path, { turn: chat.turn, message }))
      write('')
      observe('')
    })
  }
  function clear() {
    run(async () => {
      await api(path + '/clear', {})
      sessionStorage.removeItem(store)
      setKey(makeId())
      show({ turn: 0, history: [] })
      write('')
      observe('')
    })
  }
  async function recognize(source: File) {
    fail('')
    if (source.size > 2 * 1024 * 1024) {
      fail('请选择不超过 2 MB 的照片。')
      return
    }
    setReading(true)
    try {
      const url = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader()
        reader.onerror = () => reject(Error('无法读取照片'))
        reader.onload = () => resolve(String(reader.result))
        reader.readAsDataURL(source)
      })
      const data = await api<{ observation: string }>('care/photo', { image: url.split(',')[1] })
      observe(data.observation)
    } catch (e) {
      fail((e as Error).message)
    } finally {
      setReading(false)
    }
  }
  return (
    <section aria-label="售后诊断" className="cs-consult">
      {last && (
        <>
          {chat.history.length > 1 && (
            <details className="cs-trace">
              <summary>之前的对话 · 最近 {chat.history.length - 1} 轮</summary>
              {chat.history.slice(0, -1).map((v, i) => (
                <div key={i}>
                  <b>{v.message}</b>
                  <p>{v.answer}</p>
                </div>
              ))}
            </details>
          )}
          <div className="cs-split cs-last">
            <strong>{last.message}</strong>
            <button className="link" onClick={clear}>
              <RotateCcw size={13} /> 清空对话
            </button>
          </div>
          <div aria-live="polite">
            <ConsultationResult item={last} />
          </div>
          {task?.stage === 'failed' && <p role="alert">自动核查失败，请在到货跟进中重试或转人工核实。</p>}
          {last.followup && task && (
            <div className="cs-controls">
              <button onClick={() => ask('已找到')}>配件已找到，结束跟进</button>
              {last.followup.stage === 'review' &&
                last.intent !== 'confirm' &&
                last.followup.issue !== 'wrong' &&
                last.status === 'clarify' && (
                  <button onClick={() => ask('仍然缺件')}>客户确认仍然缺件</button>
                )}
            </div>
          )}
          {last.status === 'candidate' && (
            <div className="cs-controls">
              <button className="primary" onClick={() => transfer(last, key, chat.turn)}>
                转{last.issue === 'wrong' ? '错件' : '缺件'}工单 <ArrowRight size={16} />
              </button>
            </div>
          )}
        </>
      )}
      <label htmlFor="cs-consult">{last ? '补充或更正' : '客户描述'}</label>
      <textarea
        id="cs-consult"
        placeholder={
          last ? '填写客户补充的信息或更正之前的描述' : '描述遇到的现象，也可以直接询问配件、物流或补发期限。'
        }
        maxLength={350}
        value={draft}
        onChange={(e) => write(e.target.value)}
      />
      {!last && example && (
        <div className="cs-examples">
          <small>试填</small>
          {[example, '包裹都签收了吗', '还能申请补发吗，期限是多久'].map((q) => (
            <button key={q} onClick={() => write(q)}>
              {q}
            </button>
          ))}
        </div>
      )}
      {error && <p role="alert">{error}</p>}
      {photo && (
        <div className="cs-photo">
          <b>照片识别结果 · 请核对</b>
          <p>{photo}</p>
          <button
            onClick={() => {
              write((draft + ' ' + photo).trim())
              observe('')
            }}
            disabled={draft.length + photo.length + 1 > 350}
          >
            加入描述
          </button>
          <button className="link" onClick={() => observe('')}>
            忽略
          </button>
        </div>
      )}
      <div className="cs-controls">
        {vision && (
          <>
            <input
              hidden
              type="file"
              accept="image/jpeg,image/png,image/webp"
              ref={file}
              aria-label="选择配件照片"
              onChange={(e) => {
                const f = e.target.files?.[0]
                if (f) recognize(f)
                e.target.value = ''
              }}
            />
            <button onClick={() => file.current?.click()} disabled={reading}>
              <Camera size={16} />
              {reading ? '读取中…' : '识别照片'}
            </button>
          </>
        )}
        <button className="primary" disabled={!draft.trim() || reading} onClick={() => ask()}>
          {busy ? '正在核查…' : last ? '继续排查' : '开始排查'} <CornerDownLeft size={15} />
        </button>
      </div>
    </section>
  )
}
