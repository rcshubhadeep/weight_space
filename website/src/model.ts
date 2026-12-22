import data from './data.json' with {type:'json'}

export const flatten=(w:typeof data.writer)=>[...w['0.weight'].flat(), ...w['2.weight'].flat(), ...w['0.bias'], ...w['2.bias']]
export const written=flatten(data.writer), fitted=flatten(data.fitted)

// Same UTF-8 byte n-grams, CRC32 bins and frozen projection as weights_only_sms.py.
export function encode(text:string){
 const fold:Record<string,string>=data.fold
 const bytes=new TextEncoder().encode(Array.from(text,c=>fold[c]??c.toLowerCase()).join(''))
 const hist=new Float32Array(1024)
 let total=0
 for(let start=0;start<bytes.length;start++){
  let crc=-1
  for(let i=start;i<Math.min(start+3,bytes.length);i++){
   crc^=bytes[i]
   for(let b=0;b<8;b++)crc=(crc>>>1)^((crc&1)?0xedb88320:0)
   hist[(~crc)&1023]++
   total++
  }
 }
 const x=Array(8).fill(0)
 hist.forEach((n,i)=>{
  const val=Math.sqrt(n/(total||1))-data.center[i]
  data.projection[i].forEach((p,j)=>x[j]+=val*p)
 })
 return x
}
export function forward(x:number[],w:number[]){
 const layer=(input:number[],start:number,bias:number,n:number)=>Array.from({length:n},(_,i)=>
  input.reduce((sum,v,j)=>sum+v*w[start+i*input.length+j], w[bias+i]))
 const hidden=layer(x,0,40,4).map(v=>Math.max(0,v))
 const scores=layer(hidden,32,44,2)
 const spam=1/(1+Math.exp(scores[0]-scores[1]))
 return {hidden,scores,spam}
}
export function evaluate(w:number[]){
 const matrix=[[0,0],[0,0]]
 data.vectors.forEach((v,i)=>matrix[Number(data.labels[i]==='spam')][Number(forward(v,w).spam>.5)]++)
 const [[a,b],[c,d]]=matrix
 return {matrix,correct:a+d,f1:100*(a/(2*a+b+c)+d/(2*d+b+c))}
}
