// Build a portable index from the research catalog. Fail on missing evidence.
import {readFileSync,writeFileSync,existsSync,readdirSync,statSync} from 'node:fs'
const root=new URL('../',import.meta.url)
const assets=new URL('./public/',import.meta.url)
for(const name of readdirSync(assets,{recursive:true})){
 const file=statSync(new URL(name.replaceAll('\\','/'),assets))
 if(file.isFile() && (/\.(safetensors|gguf|onnx|onnx_data)$/i.test(name)||file.size>16*1024**2))
  throw Error('Keep checkpoints and large assets outside the website public directory: '+name)
}
const read=p=>readFileSync(new URL(p,root),'utf8')
const entries=[]
function add(topic,method,title,summary,...sources){
 for(const path of sources) if(!existsSync(new URL(path,root)))throw Error(path)
 entries.push({topic,method,title,summary,sources})
}
const groups=['Weight edits','Small networks','Neural programs','Triage & transfer','Classification','Generation']
const methods=['Fitted','Written','Hybrid','Rules','Control']
let group=-1
for(const line of read('docs/EXPERIMENT_CATALOG.md').split(/\r?\n/)){
 if(line.startsWith('## Early edits'))group=0
 else if(group>=0 && line.startsWith('## '))group++
 if(!line.startsWith('| ')||group<0||group>=groups.length)continue
 const [title,summary,links]=line.slice(2,-1).split(' | ').map(t=>t.trim())
 if(title==='Experiment')continue
 const paths=Array.from(links.matchAll(/\]\(([^)]+)\)/g),m=>m[1].startsWith('../')?m[1].slice(3):'docs/'+m[1])
 if(!paths.length)throw Error(title)
 let m=0
 if(/^(Hand repair|Written pretrained|SMS weights-only)/.test(title))m=1
 if(/^(Manually factored|Compile beacon|Chunked streaming|Temporal ordering|Explicit event|Hard Sudoku)/.test(title))m=3
 if(/^(Embedding-table|SST-2 standalone|Contrast channel|Written routing|Priority cutoff|Shifted memos|Source-format)/.test(title))m=2
 if(/^(Crossed adjective|Deletion masks|Strength interval|Standalone donor|Should I edit)/.test(title))m=4
 const topic=title==='Hard Sudoku'?'Constraints & grids':groups[group]
 add(topic,methods[m],title,summary,...paths)
}
const grids='Constraints & grids',memory='Memory & adaptation'
add('Classification','Fitted','SMS · LoRA and four-shot controls','On 256 balanced messages the two-row Qwen edit reached 92.57 macro F1, LoRA 88.67 and four-shot prompting 74.37. These follow-up comparisons reuse the original test set.','results/sms_controls/README.md','examples/sms_controls.py')
add(grids,'Written','ARC · downward shift','A writer supplied convolution weights from worked examples. On one puzzle the written network solved both test grids, the fitted one solved one and zero weights solved neither.','results/arc_child/README.md')
add(grids,'Written','ARC · fixed architecture','A single convolution solved 3 of 12 public training puzzles. The parent solved 12 directly. Two children matched both the demonstrations and every test grid.','results/arc_cohort/report.json','examples/arc_cohort.py')
add(grids,'Hybrid','ARC · flexible architecture','The writer chose primitives and weights. Programs solved all 12 public puzzles, including four requiring no weights. Gradient descent on the same architectures averaged 8.33.','docs/ARC_WRITER.md')
add(grids,'Control','ARC · new task suite','16 generated puzzles across eight rule families. Each has three demonstrations and six tests, including three larger grids. This is an evaluation set.','results/novel_tasks/suite_20261210/README.md')
add('Generation','Control','Spider · SQL schema prompting','On six authored questions, including the database schema raised correct answers from zero to four. No weight edit was evaluated.','results/spider_schema_baseline/report.json')
add(memory,'Hybrid','Django · repository memory','On 229 later SWE-bench issues, expanding memory from 200 to 561 fixes raised first-choice hits from 114 to 130. Ridge got 138. Reference fix paths were available.','results/repo_memory/README.md')
add(memory,'Rules','SymPy and scikit-learn · test routing','A rule shortlist raised Qwen hits from 21 to 43 of 77 on SymPy and from 27 to 30 of 46 on scikit-learn. It hurt Opus on both.','results/memlet_replay/README.md')
add(memory,'Hybrid','Firefox · policy correction','The learned policy got 110 of 144 future decisions right. After the rule changed it got 1 of 15 affected decisions right. Old safeguards blocked five updates.','results/memlet_policy/README.md')
add(memory,'Hybrid','Firefox · two-speed memory','Two-speed memory led overall with 123 of 224. Fast ridge won on the changed policy subset with 35 of 40 against 25 of 40. Routing policies were simulated.','results/two_speed_memory/README.md')
add(memory,'Hybrid','Online routing · vocabulary shift','On a 96-ticket synthetic stream the frozen classifier got 56 right. Both adaptive runs got 68. A numerical fit beat the local Qwen writer in the promotion round.','results/online_routing/README.md','examples/online_routing.py')
const cases=JSON.parse(read('results/recall_correction/cases.json'))
add(memory,'Control','Recall correction · source selection',cases.filter(r=>r.expected===r.selected).length+' of '+cases.length+' recorded cases matched the expected source or abstention. These are diagnostic cases.','results/recall_correction/cases.json','examples/recall_correction.py')
const outcomes=JSON.parse(read('website/outcomes.json'))
const demos={
 'Hand repair of a paddle policy':'paddle',
 'Spurious feature removal':'spurious',
 'SMS weights-only neural head':'network',
 'ARC · downward shift':'shift',
 'ARC · fixed architecture':'arc',
 'SMS spam':'sms',
 'AG News':'ag_news',
 'SMS · LoRA and four-shot controls':'controls',
 'Firefox · two-speed memory':'firefox'
}
for(const e of entries){
 if(!outcomes[e.title])throw Error('Missing result: '+e.title)
 e.outcome=outcomes[e.title]
 e.demo=demos[e.title]||''
 e.mode=!e.demo?'Report':['sms','ag_news','controls','firefox'].includes(e.demo)?'Replay':'Live'
}
const records=JSON.parse(read('results/two_speed_memory/records.json'))
const firefox=records.map(({regime,preds,label})=>[regime,preds.two_speed===label,preds.rec_fast===label])
const {predictions}=JSON.parse(read('results/sms_controls/report.json'))
writeFileSync(new URL('src/replays.json',import.meta.url),JSON.stringify({firefox,predictions})+'\n')
if(entries.length<60)throw Error('Check catalog format')
writeFileSync(new URL('src/catalog.json',import.meta.url),JSON.stringify(entries,null,2)+'\n')
console.log(entries.length+' research entries')
