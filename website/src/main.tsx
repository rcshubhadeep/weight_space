import React,{useState,useEffect,useMemo} from 'react'
import {createRoot} from 'react-dom/client'
import {ArrowDown,ArrowUpRight,ArrowRight,Download,RotateCcw,Shuffle,LibraryBig,Maximize2,Minimize2,Activity,ChevronDown,Info} from 'lucide-react'
import '@fontsource-variable/inter'
import '@fontsource/ibm-plex-mono/latin-500.css'
import './style.css'
import {encode,evaluate,forward,written,fitted} from './model'
import data from './data.json'
import {Qwen} from './Qwen'
import probe from './probe.json'
import Library from './Library'
import Surface from './Surface'
import mark from '../mark.svg'

const repo="https://github.com/rcshubhadeep/weight_space"
const names=['Overview','Playground','Experiments','Results']
function Header(){
 const [active,set]=useState(0)
 useEffect(()=>{
  const sections=names.map(n=>document.getElementById(n.toLowerCase())!)
  const scroll=()=>set(window.scrollY+innerHeight>=document.documentElement.scrollHeight-3?3:
   sections[3].getBoundingClientRect().top<Math.min(400,innerHeight*.55)?3:
   sections[2].getBoundingClientRect().top<160?2:
   sections[1].getBoundingClientRect().top<160?1:0)
  scroll();window.addEventListener('scroll',scroll)
  return ()=>window.removeEventListener('scroll',scroll)
 },[])
 return <header><div className="wrap bar">
 <a className="brand" href="#overview"><img src={mark} alt=""/>Weight Space</a>
 <nav>{names.map((n,i)=><a key={n} className={active===i?'current':''} href={'#'+n.toLowerCase()}>{n}</a>)}</nav>
 <a className="git" href={repo} target="_blank" rel="noreferrer" aria-label="GitHub repository">
 <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor"><path d="M12 .5a12 12 0 0 0-3.79 23.39c.6.11.82-.26.82-.58v-2.2c-3.34.73-4.04-1.42-4.04-1.42-.55-1.39-1.34-1.76-1.34-1.76-1.09-.75.09-.73.09-.73 1.2.09 1.84 1.24 1.84 1.24 1.07 1.84 2.81 1.31 3.49 1 .11-.78.42-1.31.76-1.61-2.67-.3-5.47-1.33-5.47-5.93 0-1.31.47-2.38 1.24-3.22-.12-.3-.54-1.52.12-3.18 0 0 1.01-.32 3.3 1.23a11.5 11.5 0 0 1 6 0c2.3-1.55 3.3-1.23 3.3-1.23.66 1.66.24 2.88.12 3.18.77.84 1.24 1.91 1.24 3.22 0 4.61-2.81 5.63-5.49 5.92.43.37.82 1.1.82 2.22v3.29c0 .32.22.69.83.58A12 12 0 0 0 12 .5Z"/></svg>
 <span>GitHub</span><ArrowUpRight size={14}/></a>
 </div></header>
}
const signed=(v:number)=>(v>=0?'+':'')+v.toFixed(2)
const pos=(layer:number,i:number)=>[74+layer*233,212+(i-([8,4,2][layer]-1)/2)*[43,81,139][layer]]
const output=['Ham','Spam']
function label(k:number){
 if(k<32)return 'X'+(k%8+1)+' → H'+(Math.floor(k/8)+1)
 if(k<40)return 'H'+(k%4+1)+' → '+output[Math.floor((k-32)/4)]
 return 'Bias → '+(k<44?'H'+(k-39):output[k-44])
}
function Diagram({layers,w,sel,pick}:{layers:number[][],w:number[],sel:number,pick:(i:number)=>void}){
 const [hover,over]=useState<number|null>(null)
 return <svg viewBox="0 0 622 399" className="net" aria-label="Network diagram. Use the weight selector below for keyboard access.">
 {['INPUT · 8','HIDDEN · 4','OUTPUT · 2'].map((n,l)=><text className="axis" key={l} x={pos(l,0)[0]} y="25">{n}</text>)}
 {w.slice(0,40).map((v,i)=>{
  const l=Number(i>=32),n=l?4:8
  const [x,y]=pos(l,i%n),[a,b]=pos(l+1,Math.floor((i-l*32)/n))
  const on=i===sel||i===hover
  return <g key={i} className="edge" onClick={()=>pick(i)} onPointerEnter={()=>over(i)} onPointerLeave={()=>over(null)}>
    <title>{label(i)+'   '+signed(v)}</title>
    <line x1={x} y1={y} x2={a} y2={b} stroke={v<0?'#b17d61':'#676790'} opacity={on?1:.2+Math.min(.56,Math.abs(v)*.55)} strokeWidth={on?3.6:1+Math.abs(v)*1.6}/>
    <line x1={x} y1={y} x2={a} y2={b} stroke="transparent" strokeWidth="12"/>
  </g>
 })}
 {layers.map((values,l)=>values.map((v,i)=>{
  const [x,y]=pos(l,i),r=[13,19,24][l],k=l===1?40+i:44+i
  const color=v<0?'#ac7657':'#646389'
  return <g key={l+'-'+i} className={l?'edge':''} transform={'translate('+x+' '+y+')'} onClick={()=>l&&pick(k)}>
   <title>{(l===2?output[i]:(l?'H':'X')+(i+1))+'  '+v.toFixed(3)+(l?' · Click to edit bias':'')}</title>
   <circle r={r+3} fill="white" stroke={l&&sel===k?'#33354e':'#e6e5f1'} strokeWidth="1.5"/>
   <circle r={r} fill={color} fillOpacity={.07+Math.min(.93,Math.abs(v)*.76)} stroke={color} strokeOpacity=".6"/>
   <text y="4" fill={Math.abs(v)>0.85?'white':'#312951'}>{l===2?Math.round(100*v)+'%':(l?'H':'X')+(i+1)}</text>
   {l===2&&<text y="46">{output[i]}</text>}
  </g>
 }))}
 </svg>
}
function Play(){
 const [mode,change]=useState('Written'),[w,set]=useState(written),[sel,pick]=useState(39)
 const [msg,type]=useState(probe.examples[0].text),[full,expand]=useState(false),[detail,show]=useState(false)
 const [override,adjust]=useState<number|null>(null)
 const load=(text:string)=>{type(text);adjust(null)}

 const base=mode==='Written'?written:fitted
 const raw=useMemo(()=>encode(msg),[msg])
 const x=raw.slice()
 x[7]=override??raw[7]
 const {hidden,spam}=forward(x,w),ev=useMemo(()=>evaluate(w),[w])
 const edited=w.some((v,i)=>v!==base[i])
 const update=(v:number)=>set(w.map((n,i)=>i===sel?v:n))
 useEffect(()=>{
  if(!full)return
  const close=(e:KeyboardEvent)=>{if(e.key==='Escape')expand(false)}
  document.body.style.overflow='hidden';window.addEventListener('keydown',close)
  return ()=>{document.body.style.overflow='';window.removeEventListener('keydown',close)}
 },[full])
 return <section className={'wrap section '+(full?'full':'')} id="playground">
 <div className="sectionhead"><div><h2>Neural playground</h2><p>Edit a weight and see how a tiny SMS classifier responds.</p><a className="link" href="#qwen">Try the Qwen weight edit ↓</a></div>
 <div className="tools"><div className="tabs">{['Written','Fitted'].map(n=><button key={n} title={n==="Written"?"Directly authored tensors":"Trained with AdamW on 24 vectors"} aria-pressed={mode===n} onClick={()=>{if(mode===n)return;change(n);set(n==='Written'?written:fitted)}}>{n}</button>)}</div>
 <button title="Reset weights" aria-label="Reset weights" onClick={()=>set([...base])}><RotateCcw/></button>
 <button aria-label={full?'Exit expanded view':'Expand playground'} title="Toggle expanded view" onClick={()=>expand(!full)}>{full?<Minimize2/>:<Maximize2/>}</button>
 </div></div>
 <div className="smsIntro">
 <div className="pipeline">{['Raw SMS','Character-level byte patterns','1,024 numerical features','PCA · 8 inputs','4 hidden neurons','Ham / Spam'].map((step,i)=><React.Fragment key={step}>{i>0&&<ArrowRight aria-hidden="true"/>}<span>{step}</span></React.Fragment>)}</div>
 <p>Both networks used the same <strong>24 labeled vectors</strong> from 12 ham and 12 spam messages. For <strong>Written</strong>, the author saw only those vectors and their labels and supplied the weights directly. For <strong>Fitted</strong>, AdamW learned the weights from those same examples.</p>
 </div>
 <div className="lab">
 <div className="visual">
 <div className="panelhead"><strong><Activity/>Network</strong><span className="mono">8 → 4 → 2 &nbsp; / &nbsp; 46 parameters</span></div>
 <div className="canvas"><Diagram layers={[x,hidden,[1-spam,spam]]} w={w} sel={sel} pick={pick}/>
 <div className="legend"><span>Positive</span><span>Negative</span><button onClick={()=>set(w.map(()=>Math.round((Math.random()*2-1)*100)/100))}><Shuffle/>Randomize</button></div></div>
 <div className="editor"><div className="selector"><select aria-label="Choose a connection or bias" value={sel} onChange={e=>pick(+e.target.value)}>{w.map((_,i)=><option key={i} value={i}>{label(i)}</option>)}</select><ChevronDown/></div>
 <input type="range" min="-3" max="3" step=".01" value={w[sel]} aria-label="Weight value" onChange={e=>update(+e.target.value)}/>
 <output>{signed(w[sel])}</output><button title="Restore selected weight" aria-label="Restore selected weight" onClick={()=>update(base[sel])}><RotateCcw/></button></div>
 </div>
 <aside>
 <div className="panelhead"><strong>SMS classifier</strong><span className="live">Live</span></div>
 <div className="inspect">
 <div className="row"><label htmlFor="message">Input message</label><button className="link" onClick={()=>load(data.messages[(data.messages.indexOf(msg)+1)%4])}>Try example <ArrowRight/></button></div>
 <div className="exampleBtns">{['Free gift','Free holiday','Meeting'].map((name,i)=>{
  const text=probe.examples[i]?.text??data.messages[1]
  return <button key={name} aria-pressed={text===msg} onClick={()=>load(text)}>{name}</button>
 })}</div>
 <textarea id="message" value={msg} onChange={e=>load(e.target.value)} placeholder="Type a text message…" maxLength={2000}/>
 <div className="row"><label>Prediction</label><strong className="result">{spam>.5?'Spam':'Ham'}</strong></div>
 {[spam,1-spam].map((v,i)=><div className="score" key={i}><div className="row"><span>{i?'Ham':'Spam'}</span><b>{(v*100).toFixed(1)}%</b></div><div className="track"><div style={{width:v*100+'%',background:i?'#b0b1bc':'var(--violet)'}}/></div></div>)}
 <div className="feature">
 <div className="row"><label htmlFor="x8">Input X8 · {signed(x[7])}</label><button className="link" onClick={()=>adjust(null)}>Restore {signed(raw[7])}</button></div>
 <input id="x8" type="range" aria-label="Eighth input" min={Math.min(-3,Math.floor(raw[7]))} max={Math.max(3,Math.ceil(raw[7]))} step=".01" value={x[7]} onChange={e=>adjust(+e.target.value)}/>
 <div className="row"><button className="link" onClick={()=>adjust(0)}>Zero X8</button><small>Only this message changes</small></div>
 </div>
 <button className="row metric" aria-expanded={detail} onClick={()=>show(!detail)}><span>Test macro F1 <Info/></span><b>{ev.f1.toFixed(2)} <ChevronDown style={{transform:detail?'rotate(180deg)':''}}/></b></button>
 <small>{ev.correct}/256 correct · {edited?'Modified weights':mode==='Written'?'Written weights':'AdamW · seed 0'}</small>
 {detail&&<p className="note">{ev.matrix[0][1]} false alarms · {ev.matrix[1][0]} missed spam. Macro F1 averages both class F1 scores on a balanced test set. Prediction bars show softmax scores, which may be poorly calibrated.</p>}
 </div></aside>
 </div>
 <div className="walkthrough x8">
 <div><strong>Try changing just X8</strong>
 <p>PCA compresses the 1,024 features into eight numbers. X8 combines many byte patterns. It has no single meaning like “gift”.</p>
 <p>Choose <b>Free gift</b> and press <b>Zero X8</b>. With the original weights, Written flips to spam. Switch to Fitted and it still says ham. With <b>Free holiday</b>, zeroing X8 leaves both decisions unchanged.</p>
 <small>Ham scores for this message · original model weights</small>
 <div className="pair"><span>Network</span><span>Original X8</span><span>Current X8</span>
 {[written,fitted].map((net,i)=><React.Fragment key={i}><span>{i?'Fitted':'Written'}</span>{[raw,x].map((input,j)=><b key={j}>{(100*(1-forward(input,net).spam)).toFixed(2)}%</b>)}</React.Fragment>)}</div>
 </div>
 <p className="hint">Select a line to edit its weight. Select a hidden or output node to edit its bias. Edits stay in this tab.</p></div><Qwen msg={msg} load={load}/>
 </section>
}
const trials=[
 {name:'SMS · tiny network',source:'results/weights_only_sms/report.json',note:'24 labeled vectors · 256 test messages. The writer supplied four tensors. AdamW uses the same architecture. This split differs from the Qwen experiment.',bars:[['Random · mean',0],['Written',data.tiny.writer],['AdamW · mean',0],['Logistic regression',data.tiny.logistic]]},
 {name:'SMS · Qwen',source:'results/sms_controls/README.md',note:'64 training and 32 validation messages for the edit · 256 balanced test messages. Two output rows changed. Four-shot and LoRA were added in a follow-up on the same split.',bars:Object.values(data.sms).map((v,i)=>[['Zero-shot','Output edit','Four-shot','LoRA'][i],v.macro_f1])},
 {name:'AG News',source:'results/library_milestone/ag_news/report.json',note:'256 held-out articles. The output edit fixed 59 errors and introduced 10. The standalone classifier uses authored keyword features.',bars:Object.values(data.ag).map((v,i)=>[['Zero-shot','Keyword classifier','Output edit'][i],v.macro_f1])}
]
for(const [i,key] of [[0,'random_'],[2,'fitted_']] as const){
 trials[0].bars[i][1]=Object.entries(data.tiny).filter(([k])=>k.startsWith(key)).reduce((a,[,v])=>a+v,0)/10
}
function Results(){
 const [index,set]=useState(0),[selected,select]=useState(1)
 const {bars,source,note}=trials[index]
 return <section className="wrap section" id="results"><div className="sectionhead"><div><h2>Benchmark comparisons</h2><p>Compare recorded classification runs. Select a method to use it as the baseline.</p></div>
 <div className="tabs">{trials.map((t,i)=><button key={i} aria-pressed={index===i} onClick={()=>{set(i);select(0)}}>{t.name}</button>)}</div></div>
 <div className="chart"><div className="row"><strong>Macro F1 · 0–100</strong><a className="link" download={"weight-space-"+index+".json"} href={"data:application/json;charset=utf-8,"+encodeURIComponent(JSON.stringify({source,note,metrics:[data.tiny,data.sms,data.ag][index]},null,2))}>Export data <Download/></a></div>
 {bars.map(([name,v],i)=><button className="plot" key={name} aria-pressed={selected===i} onClick={()=>select(i)}>
 <span>{name}</span><div className="track"><div style={{width:100*Number(v)+'%'}}/></div><b>{(100*Number(v)).toFixed(2)}</b><small>{i===selected?'Baseline':signed((Number(v)-Number(bars[selected][1]))*100)}</small></button>)}
 <p className="note">{note}</p></div></section>
}
function App(){
 return <><Header/><main id="overview"><div className="hero"><div className="wrap intro">
 <div className="copy"><div className="eyebrow"><span/>Interactive research lab</div>
 <h1>Weight Space<span>.</span></h1>
 <p>Edit a neural network in your browser and explore experiments with written and fitted weights.</p>
 <div className="actions"><a className="primary" href="#playground">Open playground <ArrowDown/></a><a href="#experiments"><LibraryBig/> Browse experiments</a></div></div>
 <Surface/></div></div><Play/><Library repo={repo}/><Results/></main>
 <footer className="wrap row"><a className="brand" href="#overview"><img src={mark}/>Weight Space</a><a href={repo} target="_blank" rel="noreferrer">Research repository <ArrowUpRight/></a></footer></>
}
createRoot(document.getElementById('root')!).render(<App/>)
