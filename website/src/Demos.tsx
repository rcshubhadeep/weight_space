import {useState} from 'react'
import small from './small.json'
import sweep from './sweep.json'
import replays from './replays.json'
import {grid,classify,metrics} from './inference'

function Range({title,value,set,min=0,max,step=1,display}:{title:string,value:number,set:(v:number)=>void,min?:number,max:number,step?:number,display?:string}){
 return <label className="range">{title}<input type="range" min={min} max={max} step={step} value={value} onChange={e=>set(Number(e.target.value))}/><b>{display??value}</b></label>
}
function Paddle(){
 const [p,P]=useState(5),[b,B]=useState(2),[w,W]=useState(-1)
 const left=(x:number,y:number)=>x*w-y>=y-x
 const hits=[[5,2],[8,1],[5,8],[1,8]].filter(([x,y])=>left(x,y)===(x>y)).length
 return <><p>Change the first weight from −1 to +1 to repair the left move.</p>
 <div className="court"><i style={{left:b*10+'%'}}/><span style={{left:p*10+'%'}}/></div>
 <Range title="Paddle" value={p} set={P} min={1} max={9}/><Range title="Ball" value={b} set={B} min={1} max={9}/>
 <Range title="Weight" value={w} set={W} min={-1} max={1} step={.05}/>
 <strong>Move {left(p,b)?'left':'right'} · {hits}/4 archived moves correct</strong></>
}
function Signal(){
 const [s,S]=useState(.3),[t,T]=useState(-1.5)
 return <><p>Hold the real signal steady and change the misleading feature. Does either network switch classes?</p>
 <Range title="Signal" value={s} set={S} min={-2} max={2} step={.05}/>
 <Range title="Other feature" value={t} set={T} min={-2} max={2} step={.05}/>
 {small.nets.map((net,i)=><div className="row" key={i}>{i?'Edited':'Original'}<strong>Class {classify(net.layers,s,t)}</strong></div>)}</>
}
const colors=['#212431','#567cc2','#da6664','#51a58c','#edd074','#a3a5af','#b86ba0','#e5994a','#65c6df','#8e425a']
function preset():number[][]{
 return Array.from({length:6},(_,y)=>Array.from({length:6},(_,x)=>y===1&&x>=1&&x<=3?1:y===2&&x===3?2:0))
}
function Arc({pilot}:{pilot:boolean}){
 const [model,M]=useState(pilot?0:10),[paint,C]=useState(2),[cells,draw]=useState(preset)
 const output=grid(small.grids[model].weights,cells)
 return <>
 {!pilot&&<select aria-label="ARC network" value={model} onChange={e=>M(+e.target.value)}>{small.grids.map(({name},i)=>i>0&&<option key={name} value={i}>{name}</option>)}</select>}
 <p>Pick a color and paint the input. Each cell is predicted by the saved convolution. Black erases.</p>
 <div className="palette">{colors.map((background,i)=><button title={'Color '+i} aria-label={'Color '+i} key={i} aria-pressed={paint===i} style={{background}} onClick={()=>C(i)}/>)}</div>
 <div className="boards">{[cells,output].map((board,b)=><div key={b}>{b?'Prediction':'Input'}
 <div className="board">{board.flat().map((c,i)=>b?<span key={i} title={'Color '+c} style={{background:colors[c]}}/>:
 <button key={i} style={{background:colors[c]}} aria-label={'Cell '+(i+1)+', color '+c} onClick={()=>draw(cells.map((r,y)=>r.map((v,x)=>y*6+x===i?paint:v)))}/>)}</div></div>)}</div>
 <div className="row"><button onClick={()=>draw(preset())}>Reset drawing</button><button onClick={()=>draw(cells.map(r=>r.map(()=>0)))}>Clear</button></div></>
}
function Sweep({task}:{task:'sms'|'ag_news'}){
 const {runs,gold,chosen,labels}=sweep[task]
 const [value,V]=useState(chosen)
 const {fixed,broken,f1,matrix}=metrics(gold,runs,value,labels.length)
 return <><p>Replay 13 strengths on the same 256 examples. Zero restores Qwen’s original scores.</p>
 <Range title="Edit strength" value={value} set={V} max={runs.length-1} display={(value/4).toFixed(2)+'×'}/>
 <div className="row"><button className="link" onClick={()=>V(0)}>Original</button><button className="link" onClick={()=>V(chosen)}>Selected · {chosen/4}×</button></div>
 <p><strong>{f1.toFixed(2)} macro F1 · {fixed} fixed · {broken} broken</strong></p>
 <table><caption>Actual ↓ / predicted →</caption><thead><tr><th/>{labels.map(l=><th key={l}>{l}</th>)}</tr></thead><tbody>{matrix.map((row,i)=><tr key={i}><th>{labels[i]}</th>{row.map((v,j)=><td key={j} style={{background:i===j?'#dfeae5':'#fff'}}>{v}</td>)}</tr>)}</tbody></table></>
}
function Compare(){
 const [label,L]=useState(-1)
 const names=['Zero-shot','Four-shot','LoRA','Edited']
 const picks=[replays.predictions.zero,replays.predictions.four_shot,replays.predictions.lora,replays.predictions.edit]
 const ids=sweep.sms.gold.flatMap((y,i)=>label===-1||label===y?[i]:[])
 return <><p>Which method misses fewer spam messages? Compare correct decisions by class.</p>
 <div className="tabs">{['All','Ham','Spam'].map((v,i)=><button aria-pressed={label===i-1} onClick={()=>L(i-1)} key={v}>{v}</button>)}</div>
 {picks.map((pred,i)=><div key={i} className="row">{names[i]}<b>{ids.filter(j=>pred[j]===sweep.sms.labels[sweep.sms.gold[j]]).length}/{ids.length}</b></div>)}</>
}
function Memory(){
 const [n,N]=useState(224),[only,O]=useState(false)
 const rows=replays.firefox.slice(0,n).filter(r=>!only||r[0]==='shifted_policy')
 return <><Range title="Replay step" value={n} min={1} max={224} set={N}/>
 <label><input type="checkbox" checked={only} onChange={e=>O(e.target.checked)}/> Changed policy only</label>
 {rows.length?['Two-speed','Fast ridge'].map((name,i)=><div className="row" key={i}>{name}<b>{rows.filter(r=>r[i+1]).length}/{rows.length} correct</b></div>):<p>No changed-policy decisions yet.</p>}</>
}
export default function Demos({demo}:{demo:string}){
 switch(demo){
  case 'shift':case 'arc':return <Arc pilot={demo==='shift'}/>
  case 'spurious':return <Signal/>
  case 'paddle':return <Paddle/>
  case 'ag_news':case 'sms':return <Sweep task={demo}/>
  case 'controls':return <Compare/>
  case 'firefox':return <Memory/>
  default:return null
 }
}
