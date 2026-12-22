import React,{useEffect,useRef,useState} from 'react'
import probe from './probe.json'
const Replay=React.lazy(()=>import('./Demos'))
const download='https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/'+probe.checkpoint.split('@')[1]+'/model.safetensors?download=true'

export function Qwen({msg,load}:{msg:string,load:(s:string)=>void}){
 const worker=useRef<Worker|null>(null)
 const [file,choose]=useState<File>(),[status,progress]=useState(''),[error,fail]=useState('')
 const [result,save]=useState<{text:string,logits:number[]}>()
 const [open,toggle]=useState(false)
 const sample=probe.examples.find(e=>e.text===msg)
 const live=result?.text===msg?result.logits:null
 const values=live?[0,2].map(i=>live.slice(i,i+2)):sample?[sample.before.logits,sample.after.logits]:null
 useEffect(()=>()=>worker.current?.terminate(),[])
 function stop(){
  worker.current?.terminate()
  worker.current=null
  progress('')
 }
 function start(){
  fail('')
  progress('Preparing Qwen…')
  try{
   const w=worker.current??=new Worker(new URL('qwen/worker.mjs',document.baseURI),{type:'module'})
   w.onerror=()=>{stop();fail('Could not start Qwen. Try a current desktop browser with WebAssembly SIMD.')}
   w.onmessage=({data})=>{
    if(data.status)return progress(data.status)
    progress('')
    if(data.error)fail(data.error)
    else save({text:msg,logits:data.logits})
   }
   w.postMessage({file,text:msg})
  }catch{stop();fail('This browser could not start the local worker.')}
 }
 return <div id="qwen">
 <h2>Qwen · before and after the edit</h2>
 <p>Qwen2.5-1.5B-Instruct reads the original SMS and chooses one letter. A means ham, B means spam. X8 only affects the tiny network above.</p>
 <div className="walkthrough">
 <div><strong>What changed?</strong>
 <p>We recorded Qwen’s final activations for 32 ham and 32 spam messages. Ridge regression fitted a correction to the two rows that score A and B, just 3,072 weights. Everything else stayed frozen.</p>
 <p>On 32 separate messages, doubling the correction worked best. On 256 unseen messages, that edit fixed 117 errors and introduced 12.</p>
 <div className="pair"><span>GPU test</span><span>Correct</span><span>Macro F1</span>
 <span>Original</span><b>132/256</b><b>47.40</b><span>Edited · 2×</span><b>237/256</b><b>92.57</b></div>
 <p className="note">Macro F1 averages the two classes on a 0–100 scale. This balanced test set differs from the tiny network’s.</p>
 <button className="link" aria-expanded={open} onClick={()=>toggle(!open)}>{open?'Hide replay':'Replay the edit on all 256 messages ↓'}</button>
 <a className="link" href="https://github.com/rcshubhadeep/weight_space/blob/main/results/sms_controls/README.md">See the method, four-shot and LoRA results ↗</a>
 </div>
 <div><strong>Try a message</strong>
 <div className="examples">{probe.examples.map((e,i)=><button key={i} aria-pressed={msg===e.text} onClick={()=>load(e.text)}>{i?'Free holiday':'Free gift'}</button>)}</div>
 <textarea aria-label="Qwen message" maxLength={2000} value={msg} onChange={e=>load(e.target.value)} placeholder="Type a short SMS…"/>
 {values?<><small>{live?'Live browser run':'Recorded GPU example'}</small>
 <div className="pair"><span>Prediction</span><span>Ham</span><span>Spam</span>
 {values.map(([a,b],i)=>{
 const spam=1/(1+Math.exp(a-b))
 return <React.Fragment key={i}><span>{i?'Edited':'Original'} · {a>=b?'ham':'spam'}</span>
 {[1-spam,spam].map((v,j)=><b key={j}>{v<.00005?'<0.01':v>.99995?'>99.99':(100*v).toFixed(2)}%</b>)}</React.Fragment>
 })}</div>
 <p className="note">Scores compare A with B only. They don’t measure how likely the prediction is to be correct.</p></>:<p>Run Qwen below to score this message, or choose an example to see saved GPU scores.</p>}
 <details open={!!file||!values||undefined}><summary>Run locally with your own SMS</summary>
 <p>Download once, then select the file here. The model and your SMS stay on your device. Allow tens of seconds per message on a desktop CPU. Rounding can change close calls.</p>
 <a className="link" href={download} target="_blank" rel="noreferrer">Download from Hugging Face · 3.09 GB ↗</a>
 <input aria-label="Select model.safetensors" type="file" accept=".safetensors" onChange={e=>{stop();fail('');choose(e.target.files?.[0])}}/>
 <div className="row">{status?<button onClick={stop}>Cancel</button>:<button className="primary" disabled={!file||!msg.trim()} onClick={start}>Run Qwen</button>}
 <small role="status">{status||error}</small></div>
 </details></div></div>
 {open&&<div className="demo"><React.Suspense fallback="Loading replay…"><Replay demo="sms"/></React.Suspense></div>}
 </div>
}
