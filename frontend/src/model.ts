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
export type Workspace = {
  stock: Stock[]
  warehouses: Record<string, string>
  rank: string[]
}
export const fmt = (n: number) => n.toLocaleString('zh-CN')
export const sum = (
  r: Stock[],
  k: 'available' | 'on_hand' | 'shortage' | 'reserved' | 'incoming' | 'safety',
) => r.reduce((a, b) => a + b[k], 0)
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
