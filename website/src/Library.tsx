import {useState,lazy,Suspense} from 'react'
import {Search,ArrowUpRight,ChevronDown, X, ChevronLeft,ChevronRight} from 'lucide-react'
import catalog from './catalog.json'

const Demos=lazy(()=>import('./Demos'))
function Finding({entry:e}:{entry:typeof catalog[number]}){
 const [takeaway,metric,...columns]=e.outcome
 const [play,start]=useState(false)
 return <>
 <small>{e.topic} · {metric}</small>
 <dl className="summaryData">{columns.map(c=>{
  const cut=c.lastIndexOf(' ')
  return <div key={c}><dt>{c.slice(0,cut)}</dt><dd>{c.slice(cut+1)}</dd></div>
 })}</dl>
 <p>{takeaway}</p>
 {e.demo==='network'?<a className="try" href="#playground">Try the network ↑</a>:e.demo&&<>
 <button className="try" aria-expanded={play} onClick={()=>start(!play)}>{play?'Close':e.mode==='Live'?'Try model':'Explore replay'} <ChevronDown/></button>
 {play&&<div className="demo"><Suspense fallback="Loading…"><Demos demo={e.demo}/></Suspense></div>}</>}
 </>
}
const topics=[...new Set(catalog.map(e=>e.topic))]
const methods=['Written','Fitted','Hybrid','Rules','Control']
const featured=['SMS weights-only','SMS · LoRA','BoolQ','ARC · fixed','Firefox · two-speed','XSum generation']
const rank=(s:string)=>(featured.findIndex(t=>s.startsWith(t))+1||99)
const ordered=[...catalog].sort((a,b)=>rank(a.title)-rank(b.title))
const perPage=6
export default function Library({repo}:{repo:string}){
 const [mode,view]=useState('')
 const [q,query]=useState(''),[topic,choose]=useState(''),[method,filter]=useState(''),[page,go]=useState(0)
 const terms=q.trim().toLowerCase().split(/\s+/)
 const found=ordered.filter(e=>(!mode||e.mode===mode)&&(!method||e.method===method)&&terms.every(t=>
  [e.title,e.summary,e.topic,e.method,...e.sources].join(' ').toLowerCase().includes(t)))
 const shown=found.filter(e=>!topic||e.topic===topic)
 function reset(){go(0);query('');filter('');choose('');view('')}
 function turn(n:number){go(n);document.getElementById('experiments')?.scrollIntoView({behavior:'instant'})}
 return <section id="experiments" className="wrap section">
  <div className="sectionhead"><div><h2>Experiment library</h2>
  <p>{catalog.length} research entries across {topics.length} topics. Live models accept new inputs. Replays use recorded examples.</p></div>
  <div className="search"><Search size={17}/><input aria-label="Search experiments" placeholder="Search tasks, models, findings…" value={q} onChange={e=>{query(e.target.value);go(0)}}/>
  {q&&<button aria-label="Clear search" onClick={()=>{query('');go(0)}}><X/></button>}</div></div>
  <div className="tabs modes">{['','Live','Replay','Report'].map(v=><button key={v} onClick={()=>{reset();view(v)}} aria-pressed={v===mode}>{v==='Live'?'Live models':v==='Replay'?'Replays':v==='Report'?'Reports':'All'} {catalog.filter(e=>!v||v===e.mode).length}</button>)}</div>
  <div className="shelf"><div className="topics">{['',...topics].map(t=>
   <button key={t} aria-pressed={topic===t} onClick={()=>{choose(t);go(0)}}>{t||'All topics'}<b>{found.filter(e=>!t||e.topic===t).length}</b></button>)}</div>
  <div className="listing">
   <div className="row listtop"><small aria-live="polite">{shown.length? (page*perPage+1)+'–'+Math.min(shown.length,(page+1)*perPage)+' of '+shown.length:'No matches'}</small>
   {(q||method||topic||mode)&&<button className="link" onClick={reset}>Clear filters</button>}
   <div className="selector"><select aria-label="Filter by method" value={method} onChange={e=>{filter(e.target.value);go(0)}}><option value="">All methods</option>{methods.map(m=><option key={m}>{m}</option>)}</select><ChevronDown/></div></div>
   {shown.slice(page*perPage,(page+1)*perPage).map(e=><details key={e.title}>
   <summary><span className="tag">{e.method}</span><span>{e.title}</span>{e.demo&&<small className="kind">{e.mode}</small>}<ChevronDown size={16}/></summary>
   <div className="finding"><Finding entry={e}/>
   <div className="sources">{e.sources.map(path=><a key={path} className="link" target="_blank" rel="noreferrer" href={repo+'/blob/HEAD/'+path}>{path.split('/').pop()} <ArrowUpRight/></a>)}</div>
   </div></details>)}
   {!shown.length&&<p className="note">Try another keyword or clear the filters to see every topic.</p>}
   {shown.length>perPage&&<div className="pages row"><button disabled={!page} onClick={()=>turn(page-1)}><ChevronLeft/>Previous</button>
   <small>Page {page+1} of {Math.ceil(shown.length/perPage)}</small>
   <button disabled={(page+1)*perPage>=shown.length} onClick={()=>turn(page+1)}>Next<ChevronRight/></button></div>}
  </div></div>
 </section>
}
