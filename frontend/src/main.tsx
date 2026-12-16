import { useState, useEffect } from 'react'
import { createRoot } from 'react-dom/client'
import { Dashboard } from './Overview'
import type { Workspace } from './model'
import './style.css'

function App() {
  const [data, setData] = useState<Workspace>()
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
      <Dashboard key={String(detail)} data={data} detail={detail} />
    </main>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
