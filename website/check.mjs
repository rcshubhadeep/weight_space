import {encode,forward,written,fitted} from './src/model.ts'
import data from './src/data.json' with {type:'json'}
import assert from 'node:assert/strict'
import probe from './src/probe.json' with {type:'json'}
assert.deepEqual(probe.labels,['ham','spam'])
for(const [i,e] of probe.examples.entries()){
 const x=encode(e.text)
 const score=(v,w)=>Number(((1-forward(v,w).spam)*100).toFixed(2))
 assert.deepEqual([written,fitted].map(w=>[score(x,w),score(x.with(7,0),w)]),
  i===0?[[97.25,45.52],[99.87,66.06]]:[[21.30,28.88],[62.21,75.39]])
 for(const r of [e.before,e.after]){
  assert.ok(Math.abs(r.scores[1]-1/(1+Math.exp(r.logits[0]-r.logits[1])))<1e-10)
 }
}
data.messages.forEach((m,i)=>forward(encode(m),written).scores.forEach((v,j)=>assert.ok(Math.abs(v-data.reference[i][j])<1e-5)))
for(const [name,w] of [['writer',written],['fitted_0',fitted]])
 assert.deepEqual(data.vectors.map(v=>Number(forward(v,w).spam>.5)),data.checks[name])
console.log("Matched Python logits and both sets of 256 archived classifications.")

import {classify,grid,metrics} from './src/inference.ts'
import small from './src/small.json' with {type:'json'}
import sweep from './src/sweep.json' with {type:'json'}
import catalog from './src/catalog.json' with {type:'json'}
import replays from './src/replays.json' with {type:'json'}
for(const g of small.grids)assert.deepEqual(grid(g.weights,small.fixture),g.ref)
for(const net of small.nets){
 const pred=[]
 for(let i=-10;i<=10;i++)for(let j=-10;j<=10;j++)pred.push(classify(net.layers,i/5,j/5))
 assert.deepEqual(pred,net.checks)
}
for(const [task,trial] of Object.entries(sweep)){
 const {gold,runs,chosen,labels}=trial
 const {fixed,broken,f1}=metrics(gold,runs,chosen,labels.length)
 assert.deepEqual([fixed,broken,f1.toFixed(2)],task==='sms'?[117,12,'92.57']:[59,10,'63.07'])
}
assert.deepEqual(replays.firefox.filter(r=>r[0]==='shifted_policy').reduce(([a,b],r)=>[a+Number(r[1]),b+Number(r[2])],[0,0]),[25,35])
assert.equal(catalog.length,61)
assert.ok(catalog.every(e=>e.outcome.length>=4 && e.sources.length))
console.log('Verified 13 ARC networks, 882 classifier decisions, both Qwen sweeps, Firefox replay and library entries.')
