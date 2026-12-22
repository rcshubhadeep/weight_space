// Qwen2.5-1.5B-Instruct SMS-only forward pass. No generation or model server.
const D=1536, width=128
const round=Math.f16round || Math.fround
const split=/'[sStTmMdD]|'[rR][eE]|'[vV][eE]|'[lL][lL]|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu

export function tokenizer({vocab,merges}){
 const ranks=new Map(merges.map((key,i)=>[key,i]))
 let extra=256
 const chars=Array.from({length:256},(_,i)=>String.fromCharCode(
  i>=33&&i<=126||i>=161&&i<=172||i>=174?i:extra++))
 const encoder=new TextEncoder()
 function encode(text){
  const result=[]
  for(const [part] of text.normalize('NFC').matchAll(split)){
   let tokens=Array.from(encoder.encode(part),b=>chars[b])
   while(tokens.length>1){
    let best=Infinity,at=0
    for(let i=1;i<tokens.length;i++){
     const r=ranks.get(tokens[i-1]+' '+tokens[i])
     if(r<best){best=r;at=i}
    }
    if(best===Infinity)break
    const a=tokens[at-1],b=tokens[at],next=[]
    for(let i=0;i<tokens.length;i++){
     if(tokens[i]===a&&tokens[i+1]===b){next.push(a+b);i++}
     else next.push(tokens[i])
    }
    tokens=next
   }
   for(const token of tokens)result.push(vocab[token])
  }
  return result
 }
 return text=>{
  if(text.includes('<|'))throw Error('Please use plain SMS text without special tokens.')
  const sms=encode('user\nClassify the text. A = ham, B = spam. Answer with one letter.\nText: '+text)
  const ids=[151644,...encode('system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.'),
   151645,198,151644,...sms,151645,198,151644,...encode('assistant\nAnswer:')]
  if(ids.length>192)throw Error('Shorten this message to fit the 192-token browser limit.')
  return ids
 }
}

function bf16(bytes){
 const src=new Uint16Array(bytes), a=new Uint32Array(src.length)
 for(let i=0;i<a.length;i++)a[i]=src[i]<<16
 return new Float32Array(a.buffer)
}
function norm(x,w){
 const out=new Float32Array(x.length)
 for(let t=0;t<x.length;t+=D){
  let sum=0
  for(let i=t;i<t+D;i++)sum+=x[i]*x[i]
  const scale=1/Math.sqrt(sum/D+1e-6)
  for(let j=0;j<D;j++)out[t+j]=round(round(x[t+j]*scale)*w[j])
 }
 return out
}
function rotate(x,size){
 for(let i=0;i<64;i++){
  const freq=1e6**(-i/64)
  for(let t=0;t<x.length/size;t++){
   const c=round(Math.cos(t*freq)),s=round(Math.sin(t*freq))
   for(let h=0;h<size;h+=width){
    const j=t*size+h+i,a=x[j],b=x[j+64]
    x[j]=round(round(a*c)-round(b*s))
    x[j+64]=round(round(b*c)+round(a*s))
   }
  }
 }
}
function attention(q,k,v,n){
 rotate(q,D);rotate(k,256)
 const out=new Float32Array(n*D),logits=new Float64Array(n)
 for(let t=0;t<n;t++)for(let head=0;head<12;head++){
  const row=t*D+head*width,kv=Math.floor(head/6)*width
  let max=-Infinity
  for(let j=0;j<=t;j++){
   let val=0
   for(let i=0;i<width;i++)val+=q[row+i]*k[j*256+kv+i]
   logits[j]=val/Math.sqrt(width);max=Math.max(max,logits[j])
  }
  let sum=0
  for(let j=0;j<=t;j++)sum+=logits[j]=Math.exp(logits[j]-max)
  for(let j=0;j<=t;j++){
   const coef=logits[j]/sum
   for(let i=0;i<width;i++)out[row+i]+=coef*v[j*256+kv+i]
  }
 }
 return out.map(round)
}
export async function verify(file,hashes,notify){
 if(file.size!==3087467144)throw Error('Choose the original 3.09 GB model.safetensors file.')
 const chunk=32*1024**2
 for(let i=0;i<hashes.length;i++){
  const bytes=await file.slice(i*chunk,(i+1)*chunk).arrayBuffer()
  const digest=await crypto.subtle.digest('SHA-256',bytes)
  const hash=Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('')
  if(hash!==hashes[i])throw Error('Checkpoint mismatch. Use the version linked here.')
  notify('Checking file · '+Math.round((i+1)*100/hashes.length)+'%')
 }
}
export async function run(file,ids,wasm,heads,notify){
 const {instance}=await WebAssembly.instantiate(wasm,{env:{abort(){throw Error('CPU kernel failed')}}})
 const {memory,multiply}=instance.exports
 const n=ids.length,blocks=Math.ceil(n/32),bytes=blocks*32*8960*4
 const wp=65536,xp=wp+8960*D*2,yp=xp+bytes
 memory.grow(Math.ceil((yp+bytes)/65536))
 const input=new Float32Array(memory.buffer,xp,bytes/4),output=new Float32Array(memory.buffer,yp,bytes/4)
 const read=(offset,length)=>file.slice(offset,offset+length).arrayBuffer()
 const len=Number(new DataView(await read(0,8)).getBigUint64(0,true))
 const meta=JSON.parse(new TextDecoder().decode(await read(8,len)))
 const tensor=name=>{
  const [a,b]=meta['model.'+name].data_offsets
  return read(8+len+a,b-a)
 }
 let x=new Float32Array(n*D)
 for(let i=0;i<n;i++){
  const offset=8+len+meta['model.embed_tokens.weight'].data_offsets[0]+ids[i]*D*2
  x.set(bf16(await read(offset,D*2)),i*D)
 }
 for(let l=0;l<28;l++){
  notify('Layer '+(l+1)+' of 28')
  const prefix='layers.'+l+'.'
  const vector=async name=>bf16(await tensor(prefix+name))
  async function linear(name,src,bias=false){
   const key=prefix+name+'.weight'
   const [rows,cols]=meta['model.'+key].shape
   new Uint8Array(memory.buffer,wp,rows*cols*2).set(new Uint8Array(await tensor(key)))
   for(let t=0;t<n;t++){
    const start=(t>>5)*cols*32+(t%32)
    for(let i=0;i<cols;i++)input[start+32*i]=src[t*cols+i]
   }
   multiply(wp,xp,yp,cols,rows,blocks)
   const result=new Float32Array(n*rows)
   const b=bias?await vector(name+'.bias'):null
   for(let t=0;t<n;t++){
    const start=(t>>5)*rows*32+(t%32)
    for(let i=0;i<rows;i++)result[t*rows+i]=round(output[start+32*i]+(b?b[i]:0))
   }
   return result
  }
  const h=norm(x,await vector('input_layernorm.weight'))
  const q=await linear('self_attn.q_proj',h,true)
  const k=await linear('self_attn.k_proj',h,true)
  const v=await linear('self_attn.v_proj',h,true)
  const a=await linear('self_attn.o_proj',attention(q,k,v,n))
  for(let i=0;i<x.length;i++)x[i]=round(x[i]+a[i])
  const y=norm(x,await vector('post_attention_layernorm.weight'))
  const gate=await linear('mlp.gate_proj',y)
  const up=await linear('mlp.up_proj',y)
  for(let i=0;i<up.length;i++)up[i]=round(up[i]*round(gate[i]/(1+Math.exp(-gate[i]))))
  const down=await linear('mlp.down_proj',up)
  for(let i=0;i<x.length;i++)x[i]=round(x[i]+down[i])
 }
 const last=norm(x.subarray(-D),bf16(await tensor('norm.weight')))
 const logits=Array.from({length:4},(_,row)=>round(last.reduce((sum,v,i)=>sum+v*heads[row*D+i],0)))
 if(!logits.every(Number.isFinite))throw Error('Unable to score this input.')
 return logits
}
