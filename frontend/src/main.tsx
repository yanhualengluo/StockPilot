import { useState, useEffect } from 'react'
import { createRoot } from 'react-dom/client'
import { Dashboard } from './Overview'
import type { Workspace } from './model'
import './style.css'

type Answer = {
  answer: string
  data?: { sql: string; params: string[] }
  rules?: { hits: { id: string; text: string }[] }
}
function App() {
  const [data, setData] = useState<Workspace>()
  const [session, setSession] = useState<string>()
  const [reply, setReply] = useState<Answer>()
  const [busy, setBusy] = useState(false)
  async function ask(question: string) {
    if (busy) return
    setReply(undefined)
    setBusy(true)
    try {
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, session }),
      })
      const body = await res.json()
      if (!res.ok) throw Error(typeof body.detail === 'string' ? body.detail : '请核对问题')
      setReply(body.result)
      setSession(body.session)
    } catch (e) {
      setReply({ answer: e instanceof Error ? e.message : '请求失败' })
    } finally {
      setBusy(false)
    }
    window.scrollTo({ top: 0 })
  }
  const [detail, setDetail] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => {
    fetch('/api/workspace')
      .then((r) => {
        if (!r.ok) throw Error('库存加载失败')
        return r.json()
      })
      .then(setData)
      .catch((e) => setError(e.message))
  }, [])
  if (!data) return <main>{error || '正在读取库存…'}</main>
  return (
    <main>
      <div className="split wrap" style={{ marginBottom: 24 }}>
        <h2>StockPilot · 库存工作台</h2>
        <button onClick={() => setDetail(!detail)}>{detail ? '返回总览' : '查看全部明细'}</button>
      </div>
      {(reply || busy) && (
        <section className="panel" id="answer" aria-live="polite" style={{ marginBottom: 20 }}>
          <div className="split">
            <h2>库存助手</h2>
            <button
              disabled={busy}
              onClick={() => {
                setSession(undefined)
                setReply(undefined)
              }}
            >
              新会话
            </button>
          </div>
          <p>{busy ? '正在查询…' : reply?.answer}</p>
          {reply?.data && (
            <details>
              <summary>查看 SQL 与参数</summary>
              <pre style={{ whiteSpace: 'pre-wrap' }}>{reply.data.sql}</pre>
              {reply.data.params.join(' · ')}
            </details>
          )}
          {reply?.rules?.hits.map((r) => (
            <details key={r.id}>
              <summary>{r.id}</summary>
              {r.text}
            </details>
          ))}
        </section>
      )}
      <Dashboard ask={ask} key={String(detail)} data={data} detail={detail} />
    </main>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
