import {tokenizer,verify,run} from './engine.mjs'

let model
const notify=status=>postMessage({status})
async function asset(name){
 const response=await fetch(new URL(name,import.meta.url))
 if(!response.ok)throw Error('Could not load '+name)
 return response.arrayBuffer()
}
async function prepare(file){
 const bytes=await asset('tokens.gz')
 const stream=new Blob([bytes]).stream()
 const payload=await new Response(new Uint8Array(bytes)[0]===31?
  stream.pipeThrough(new DecompressionStream('gzip')):stream).json()
 await verify(file,payload.hashes,notify)
 return {file,encode:tokenizer(payload),wasm:await asset('matmul.wasm'),
  heads:new Float32Array(await asset('heads.bin'))}
}
self.onmessage=async ({data})=>{
 try{
  model??=await prepare(data.file)
  const {file,encode,wasm,heads}=model
  postMessage({logits:await run(file,encode(data.text),wasm,heads,notify)})
 }catch(e){postMessage({error:e.message||'Unable to run Qwen in this browser.'})}
}
