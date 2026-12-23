// Cost of 24-bit rounding of x87 results in a vertex transform, by how it is emitted.
const u=n=>{const r=[];do{let b=n&127;n>>>=7;if(n)b|=128;r.push(b)}while(n);return r};
const s=n=>{n=BigInt(n);const r=[];for(;;){let b=Number(n&127n);n>>=7n;if((n===0n&&!(b&64))||(n===-1n&&(b&64))){r.push(b);return r}r.push(b|128)}};
const f64=x=>[...new Uint8Array(new Float64Array([x]).buffer)];
const vec=a=>[...u(a.length),...a.flat()];
const sec=(id,b)=>[id,...u(b.length),...b];
const F64=0x7c,I32=0x7f,I64=0x7e,V=0x7b,F32=0x7d;
const get=i=>[0x20,...u(i)],set=i=>[0x21,...u(i)],tee=i=>[0x22,...u(i)];
const simd=n=>[0xfd,...u(n)];
const v128=c=>{const b=[];let x=BigInt.asUintN(64,BigInt(c));for(let i=0;i<8;i++){b.push(Number(x&255n));x>>=8n}return [...simd(12),...b,...b]};
const D=(1n<<29n)-1n;
const P=0,N=1,X=3,Y=4,Z=5,W=6,T=7,VX=9,VN=10,C1=11,CH=12,CD=13,L=14,FS=15;
const variants={
 none:e=>e,
 simd:e=>[...e,...simd(20),...tee(VX),...get(VX),0x41,29,...simd(205),...v128(1n),...simd(78),...v128(D>>1n),...simd(206),...get(VX),...get(VX),...simd(71),...tee(VN),...simd(78),...simd(206),...v128(D),...get(VN),...simd(78),...simd(79),...simd(33),0],
 simdlocal:e=>[...e,...simd(20),...tee(VX),...get(VX),0x41,29,...simd(205),...get(C1),...simd(78),...get(CH),...simd(206),...get(VX),...get(VX),...simd(71),...tee(VN),...simd(78),...simd(206),...get(CD),...get(VN),...simd(78),...simd(79),...simd(33),0],
 simdnonan:e=>[...e,...simd(20),...tee(VX),...get(VX),0x41,29,...simd(205),...get(C1),...simd(78),...get(CH),...simd(206),...simd(206),...get(CD),...simd(79),...simd(33),0],
 demote:e=>[...e,0xb6,0xbb],
 check:e=>[...e,...tee(T),0xb6,...tee(FS),0xbc,0x41,1,0x74,0x41,...s(1<<24),0x6b,0x41,...s(-(1<<25)),0x4f,0x04,F64,...get(T),0xbd,...tee(L),...get(L),0x42,29,0x88,0x42,1,0x83,0x42,...s(D>>1n),0x7c,0x7c,0x42,...s(~D),0x83,0xbf,0x05,...get(FS),0xbb,0x0b],
 int:e=>[...e,0xbd,...tee(L),...get(L),0x42,29,0x88,0x42,1,0x83,0x42,...s(D>>1n),0x7c,0x7c,0x42,...s(~D),0x83,0xbf],
};
const K=[[.8,-.2,.3,1.5],[.1,.9,-.1,-2.5],[-.3,.2,.7,3.5],[.01,.02,.9,4]].map(r=>r.map(Math.fround));
const wasm=(decl,body)=>{const code=[...decl,...body];return new Uint8Array([0,97,115,109,1,0,0,0,
  ...sec(1,vec([[0x60,2,I32,I32,0]])),...sec(3,vec([[0]])),...sec(5,vec([[0,4]])),
  ...sec(7,vec([[1,109,2,0],[1,102,0,0]])),...sec(10,vec([[...u(code.length),...code]]))])};
const loop=body=>[0x03,0x40,...body,...get(P),0x41,16,0x6a,...set(P),...get(N),0x41,1,0x6b,...tee(N),0x0d,0,0x0b,0x0b];
/** On binary64, `rnd` after each operation; `last`: not where a float store follows. */
function build(rnd,last){
 const mul=(a,b)=>rnd([...a,...b,0xa2]),add=(a,b)=>rnd([...a,...b,0xa0]);
 const c=x=>[0x44,...f64(x)];
 const row=k=>add(add(add(mul(get(X),c(k[0])),mul(get(Y),c(k[1]))),mul(get(Z),c(k[2]))),c(k[3]));
 const ld=(o,l)=>[...get(P),0x2a,2,o,0xbb,...set(l)];
 const st=(o,k)=>{const v=[...row(k),...get(W),0xa2];return [...get(P),...(last?v:rnd(v)),0xb6,0x38,2,...u(o+4096*16)]};
 const body=[...v128(1n),...set(C1),...v128(D>>1n),...set(CH),...v128(D),...set(CD),
  ...loop([...ld(0,X),...ld(4,Y),...ld(8,Z),...rnd([...c(1),...row(K[3]),0xa3]),...set(W),...st(0,K[0]),...st(4,K[1]),...st(8,K[2])])];
 return wasm(vec([[1,I32],[4,F64],[2,F64],[5,V],[1,I64],[1,F32]].map(([n,t])=>[...u(n),t])),body);
}
/** On binary32; `chk`: a result that x87 would hold outside its range leaves (here: traps). */
function build32(chk){
 let nt=0;const fresh=()=>6+nt++;const isNum=a=>a[0]===0x43;
 const bits=t=>[...get(t),0xbc,0x41,1,0x74];
 const zeroOk=(a,b,t)=>[...bits(t),0x04,0x40,0x00,0x05,...a,0x43,0,0,0,0,0x5b,...(isNum(b)?[]:[...b,0x43,0,0,0,0,0x5b,0x72]),0x45,0x04,0x40,0x00,0x0b,0x0b];
 const c=x=>[0x43,...new Uint8Array(new Float32Array([x]).buffer)];
 const mul=(a,b)=>{if(!chk)return[...a,...b,0x94];const p=a.length>3?fresh():0;const t=fresh();const A=p?get(p):a;
  return[...(p?[...a,...set(p)]:[]),...A,...b,0x94,...set(t),...bits(t),0x41,...s(1<<24),0x6b,0x41,...s(-(1<<25)),0x4f,0x04,0x40,...zeroOk(A,b,t),0x0b,...get(t)]};
 const add=(a,b)=>{if(!chk)return[...a,...b,0x92];const t=fresh();return[...a,...b,0x92,...set(t),...bits(t),0x41,...s(-(1<<24)),0x4f,0x04,0x40,0x00,0x0b,...get(t)]};
 const X=2,Y=3,Z=4,W=5,row=k=>add(add(add(mul(get(X),c(k[0])),mul(get(Y),c(k[1]))),mul(get(Z),c(k[2]))),c(k[3]));
 const ld=(o,l)=>[...get(P),0x2a,2,o,...set(l)],st=(o,k)=>[...get(P),...row(k),...get(W),0x94,0x38,2,...u(o+4096*16)];
 const body=loop([...ld(0,X),...ld(4,Y),...ld(8,Z),...c(1),...row(K[3]),0x95,...set(W),...st(0,K[0]),...st(4,K[1]),...st(8,K[2])]);
 return wasm(vec([[...u(4+nt),F32]]),body);
}
const list=[['f32',build32(false)],['f32 checked',build32(true)]];
for(const [name,r] of Object.entries(variants)){list.push([name,build(r,false)]);if(name!=='none')list.push([name+'+st',build(r,true)])}
const M=2000,run=[];
for(const [name,b] of list){const x=new WebAssembly.Instance(new WebAssembly.Module(b)).exports;const m=new Float32Array(x.m.buffer);
 for(let i=0;i<4*M;i++)m[i]=((i*37)%101)/7-6;run.push({name,x,m,t:[]});}
for(const r of run)for(let k=0;k<3000;k++)r.x.f(0,M);
for(let round=0;round<15;round++)for(const r of run){const a=performance.now();for(let k=0;k<700;k++)r.x.f(0,M);r.t.push(performance.now()-a)}
const sum=r=>{let h=0;const i=new Int32Array(r.m.buffer,65536,4*M);for(const v of i)h=(Math.imul(h,31)+v)|0;return h};
const out=[process.arch+' '+process.version];
for(const r of run){r.t.sort((a,b)=>a-b);out.push(r.name.padEnd(14)+(r.t[7]*1e6/(700*M)).toFixed(2)+' ns/vertex'+' '+sum(r))}
console.log(out.join('\n'))
