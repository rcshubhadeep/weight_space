import {readFileSync as read,openAsBlob} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import assert from 'node:assert/strict'
import {run,tokenizer,verify} from '../public/qwen/engine.mjs'
import fixtures from './fixtures.json' with {type:'json'}
import probe from '../src/probe.json' with {type:'json'}
const payload=JSON.parse(gunzipSync(read('public/qwen/tokens.gz')))
const encode=tokenizer(payload)
for(const [msg,ids] of Object.entries(fixtures))assert.deepEqual(encode(msg),ids)
console.log('Matched Python token IDs.')
const wasm=read('public/qwen/matmul.wasm')
assert.ok(WebAssembly.validate(wasm))
if(process.argv[2]){
 const file=await openAsBlob(process.argv[2])
 await verify(file,payload.hashes,()=>{})
 const heads=new Float32Array(Uint8Array.from(read('public/qwen/heads.bin')).buffer)
 for(const e of probe.examples){
  console.time('inference')
  const values=await run(file,encode(e.text),wasm,heads,()=>{})
  console.timeEnd('inference')
  console.log('CPU',values,'GPU',e.before.logits,e.after.logits)
  for(const [i,gpu] of [e.before,e.after].entries()){
   const spam=1/(1+Math.exp(values[i*2]-values[i*2+1]))
   assert.ok(Math.abs(spam-gpu.scores[1])<0.04)
  }
 }
}
