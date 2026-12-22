import React,{useEffect,useRef,useState} from 'react'
import {Pause,Play} from 'lucide-react'

// A synthetic surface for illustration, independent of the classifier below.
export default function Surface(){
 const ref=useRef<HTMLCanvasElement>(null)
 const [paused,toggle]=useState(()=>matchMedia('(prefers-reduced-motion: reduce)').matches)
 useEffect(()=>{
  const canvas=ref.current!, g=canvas.getContext('2d')!
  // Paint one layer once. Only composite the cached texture during motion.
  const t=0, dx=0, dy=0, s=Math.sin, c=Math.cos, exp=Math.exp
  function paint(){
   const W=740,H=410
   g.setTransform(2,0,0,2,0,0)
   g.clearRect(0,0,W,H)
   const peak=(u:number,v:number)=>exp(-u*u-v*v)
   const point=(x:number,z:number)=>{
    const u=x+dx*0.055,v=z+dy*0.07
    const h=196*peak((u-.28+.055*s(t))/.36,(v+.19)/.5)
      +118*peak((u+.5)/.32,(v+.16+.07*c(t))/.53)
      +85*peak((u-.82)/.38,(v-.5)/.46)
      +49*peak((u+.21)/.4,(v-.87)/.41)
      +17*s(6*u+3*v+t)*c(3*v-.4*t)
    return [370+301*x+74*z,263+105*z-17*x-h,h]
   }
   for(let row=0;row<=76;row++){
    const z=row/38-1
    const dots:number[][]=[]
    for(let i=0;i<=146;i++){
     const x=i/73-1,[X,Y,h]=point(x,z)
     const opacity=Math.min(1,(1-Math.abs(x))*5,(1-Math.abs(z))*6)
     dots.push([X,Y,h,opacity])
    }
    g.globalAlpha=1
    g.fillStyle='#f9f9fa'
    g.beginPath()
    for(const [x,y] of dots)g.lineTo(x,y)
    for(let i=dots.length-1;i>=0;i--)g.lineTo(dots[i][0],dots[i][1]+5)
    g.fill()
    for(const [X,Y,h,opacity] of dots){
     const strength=Math.max(0,Math.min(1,.34+h/215+.17*s(X/55-z*5+t)))
     g.globalAlpha=opacity*(.39+.61*strength)
     g.fillStyle=strength>.79?'#414266':strength>.54?'#67658d':'#918fae'
     g.beginPath();g.arc(X,Y,.65+strength*.69,0,Math.PI*2);g.fill()

    }
   }
   g.globalAlpha=1
   for(const [x,z,len] of [[-.52,.04,67],[.32,.13,87],[.7,.63,87]]){
    const [a,b]=point(x,z)
    g.strokeStyle='#696781';g.setLineDash([3,4]);g.beginPath();g.moveTo(a,b);g.lineTo(a,b-len);g.stroke();g.setLineDash([])
    g.fillStyle='#474669';g.strokeStyle='white';g.lineWidth=2
    g.beginPath();g.arc(a,b,5,0,Math.PI*2);g.fill();g.stroke();g.lineWidth=1
    g.fillRect(a-4,b-len,9,1);g.fillRect(a,b-len-4,1,9)
   }
  }
  paint()
 },[])
 return <div className="surface"><canvas style={{animationPlayState:paused?'paused':'running'}} ref={ref} width="1480" height="820" aria-label="Illustrative parameter landscape"/>
 <button className="motion" onClick={()=>toggle(!paused)} aria-label={paused?'Play landscape':'Pause landscape'}>{paused?<Play size={13}/>:<Pause size={13}/>}</button></div>
}
