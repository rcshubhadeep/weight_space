type Layer={w:number[][],b:number[]}
export function classify(layers:Layer[],signal:number,other:number){
 let x=[signal,other]
 for(const {w,b} of layers){
  const prev=x
  x=w.map((row,i)=>row.reduce((s,v,j)=>s+v*prev[j],b[i]))
  if(w.length!==2)x=x.map(v=>Math.max(0,v))
 }
 return Number(x[1]>x[0])
}
export function grid(weights:Record<string,number[][]>,cells:number[][]){
 return cells.map((row,y)=>row.map((_,x)=>{
  const hidden=Array(10).fill(0),scores=Array(10).fill(0)
  for(const [o,v] of weights['local.bias'])hidden[o]=v
  for(const [o,i,r,c,v] of weights['local.weight']){
   if(cells[y+r-1]?.[x+c-1]===i) hidden[o]+=v
  }
  for(const [o,v] of weights['readout.bias'])scores[o]=v
  for(const [o,i,,,v] of weights['readout.weight'])scores[o]+=Math.max(0,hidden[i])*v
  return scores.indexOf(Math.max(...scores))
 }))
}
export function metrics(gold:number[],runs:number[][],step:number,n:number){
 const pred=runs[step]
 let fixed=0,broken=0
 const matrix=Array.from({length:n},()=>Array(n).fill(0))
 gold.forEach((y,i)=>{
  matrix[y][pred[i]]++
  if(runs[0][i]!==y && pred[i]===y)fixed++
  if(runs[0][i]===y && pred[i]!==y)broken++
 })
 const f1=matrix.reduce((sum,row,k)=>sum+2*row[k]/Math.max(1,
  matrix.reduce((s,r)=>s+r[k],0)+row.reduce((a,b)=>a+b,0)),0)*100/n
 return {fixed,broken,f1,matrix}
}
