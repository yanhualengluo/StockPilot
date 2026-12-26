export type Stock = {
  wh: string
  warehouse: string
  sku: string
  product: string
  category: string
  on_hand: number
  reserved: number
  incoming: number
  available: number
  safety: number
  shortage: number
  surplus: number
  region: string
}
export type Clause = {
  title: string
  id: string
  section: number
  text: string
  version: string
  start: string
  end: string | null
  limit: number
  buffer: number
}
export type Summary = {
  id: string
  session: string
  status: string
  question: string
  updated: string
  answer: string
}
export type Order = {
  id: string
  task: string
  status: string
  sku: string
  source: string
  target: string
  qty: number
  created: string
  received: string | null
  policy: string
  reviewer: string
}
export type Proposal = {
  sku: string
  source: string
  target: string
  qty: number
  product: string
  shortage: number
  capacity: number
  limit: number
  buffer: number
  source_available: number
  source_safety: number
  destination_available: number
  target_safety: number
  incoming: number
  policy: string
}
export type Assessment = {
  sku: string
  target: string
  incoming: number
  shortage: number
  need: number
  covered: number
  uncovered: number
  first_source: string | null
  first_qty: number
  limit: number
  policy: string
}
export type Job = Summary & {
  approvals?: { stage: number; actor: string; approved: boolean; revision: number }[]
  result: {
    trace_id?: string
    stage?: number
    answer: string
    question?: string
    origin?: string
    revision: number
    order?: string
    steps?: { agent: string; detail: string }[]
    elapsed_ms?: number
    plan?: { metric: string; route: string; group: string }
    data?: {
      rows?: { bucket?: string; value: number }[]
      sql: string
      params: string[]
      source: string
      repairs: unknown[]
      metadata: unknown
    }
    assessment?: Assessment
    proposal?: Proposal
    rules?: { backend?: string; mode: string; hits: Clause[]; day: string }
  }
}
export type Workspace = {
  stock: Stock[]
  warehouses: Record<string, string>
  rank: string[]
  tasks: Summary[]
  orders: Order[]
  today: string
  metrics: Record<string, string>
  books: Clause[][]
  config: {
    oidc: boolean
    tenant: string
    threshold: number
    wms: boolean
    backlog: number
    vector: string
    search: string
    model: string | null
    review: boolean
  }
  notices: { event_id: number; message: string; created: string }[]
}
export const names: Record<string, string> = {
  done: '已完成',
  clarify: '待补充',
  approval: '待审批',
  blocked: '无需执行',
  failed: '执行失败',
  running: '进行中',
  rejected: '已驳回',
  received: '已签收',
  in_transit: '运输中',
}
export const fmt = (n: number) => n.toLocaleString('zh-CN')
export const time = (s: string) =>
  new Date(s).toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  })
export const sum = (
  r: Stock[],
  k: 'available' | 'on_hand' | 'shortage' | 'reserved' | 'incoming' | 'safety',
) => r.reduce((a, b) => a + b[k], 0)
export async function api<T>(path: string, body?: unknown, key?: string, review?: string): Promise<T> {
  const r = await fetch('/api/' + path, {
    method: body ? 'POST' : 'GET',
    headers: {
      'Content-Type': 'application/json',
      'X-API-Key': sessionStorage.getItem('sp-auth') || '',
      ...(key ? { 'Idempotency-Key': key } : {}),
      ...(review ? { 'X-Review-Key': review } : {}),
    },
    body: body ? JSON.stringify(body) : undefined,
  })
  const data = await r.json().catch(() => ({}))
  if (!r.ok) throw Error(typeof data.detail === 'string' ? data.detail : '请求失败，请检查参数或重试')
  return data
}
export const makeId = () =>
  crypto.randomUUID?.() || Date.now().toString(36) + Math.random().toString(36).slice(2)
export function exportCSV(name: string, values: (number | string)[][]) {
  const content = values
    .map((row) => row.map((v) => '"' + String(v).replace(/"/g, '""') + '"').join(','))
    .join('\r\n')
  const a = document.createElement('a')
  a.download = name + '.csv'
  a.href = URL.createObjectURL(new Blob(['\ufeff' + content], { type: 'text/csv;charset=utf-8' }))
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 2000)
}

export type Progress = { id: string; step: string; state: 'running' | 'done' | 'failed'; ms?: number }
export async function streamAsk(
  question: string,
  session: string | undefined,
  progress: (v: Progress) => void,
): Promise<Job> {
  const r = await fetch('/api/ask/stream', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
      'Idempotency-Key': makeId(),
      'X-API-Key': sessionStorage.getItem('sp-auth') || '',
    },
    body: JSON.stringify({ question, session }),
  })
  if (!r.ok || !r.body) {
    const error = await r.json().catch(() => ({}))
    throw Error(typeof error.detail === 'string' ? error.detail : '提交失败，请检查连接。')
  }
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += value
      let end
      while ((end = buffer.indexOf('\n\n')) !== -1) {
        const lines = buffer.slice(0, end).split('\n')
        buffer = buffer.slice(end + 2)
        const kind = lines.find((l) => l.startsWith('event: '))?.slice(7)
        const payload = lines.find((l) => l.startsWith('data: '))?.slice(6)
        if (!payload) continue
        const parsed = JSON.parse(payload)
        if (kind === 'progress') progress(parsed)
        if (kind === 'failure') throw Error(parsed.message)
        if (kind === 'result') return parsed
      }
    }
  } finally {
    reader.releaseLock()
  }
  throw Error('连接中断，请在任务记录中核对执行结果。')
}
