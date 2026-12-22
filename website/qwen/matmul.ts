// AssemblyScript. Inputs packed in groups of 32 positions, BF16 rows in file order.
export function multiply(weights:usize,input:usize,output:usize,width:i32,rows:i32,blocks:i32):void{
 for(let b=0;b<blocks;b++){
  let addr=weights
  for(let i=0;i<rows;i++){
   let a=f32x4.splat(0),c=a,d=a,e=a,f=a,g=a,h=a,j=a
   let x=input
   for(let k=0;k<width;k++){
    const v=f32x4.splat(reinterpret<f32>(u32(load<u16>(addr))<<16))
    a=f32x4.add(a,f32x4.mul(v,v128.load(x)))
    c=f32x4.add(c,f32x4.mul(v,v128.load(x,16)))
    d=f32x4.add(d,f32x4.mul(v,v128.load(x,32)))
    e=f32x4.add(e,f32x4.mul(v,v128.load(x,48)))
    f=f32x4.add(f,f32x4.mul(v,v128.load(x,64)))
    g=f32x4.add(g,f32x4.mul(v,v128.load(x,80)))
    h=f32x4.add(h,f32x4.mul(v,v128.load(x,96)))
    j=f32x4.add(j,f32x4.mul(v,v128.load(x,112)))
    addr+=2
    x+=128
   }
   v128.store(output,a);v128.store(output,c,16);v128.store(output,d,32);v128.store(output,e,48)
   v128.store(output,f,64);v128.store(output,g,80);v128.store(output,h,96);v128.store(output,j,112)
   output+=128
  }
  input+=width*128
 }
}
