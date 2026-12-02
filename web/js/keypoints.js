// Rebuild a playable replay from keypoints for matches whose full replay was pruned.
// Full replays are kept for match 1 and every 1000th match; every other match has keypoints
// (see docs/KEYPOINTS_FORMAT.md). Index entries for those use file "kp:<match>".
const ARENA={"width":30.0,"depth":20.0,"wall_height":3.0,"boxes":[[-0.3,-0.3,0.0,0.0,20.3,3.0,"wall"],[30.0,-0.3,0.0,30.3,20.3,3.0,"wall"],[0.0,-0.3,0.0,30.0,0.0,3.0,"wall"],[0.0,20.0,0.0,30.0,20.3,3.0,"wall"],[13.5,8.5,0.0,16.5,11.5,1.5,"platform"],[5.0,14.0,0.0,8.0,18.0,1.5,"platform"],[8.0,14.0,0.0,8.4,16.0,1.25,"stair"],[8.4,14.0,0.0,8.8,16.0,1.0,"stair"],[8.8,14.0,0.0,9.200000000000001,16.0,0.75,"stair"],[9.2,14.0,0.0,9.6,16.0,0.5,"stair"],[9.6,14.0,0.0,10.0,16.0,0.25,"stair"],[10.0,4.0,0.0,10.3,9.0,3.0,"wall"],[4.0,6.0,0.0,7.0,6.3,3.0,"wall"],[3.0,10.0,0.0,4.0,11.5,1.0,"cover"],[8.0,10.0,0.0,9.5,11.0,1.0,"cover"],[11.5,15.0,0.0,12.5,16.5,1.0,"cover"],[6.0,2.0,0.0,7.5,3.0,1.0,"cover"],[14.25,8.1,0.0,15.75,8.5,1.25,"stair"],[14.25,7.699999999999999,0.0,15.75,8.1,1.0,"stair"],[14.25,7.3,0.0,15.75,7.7,0.75,"stair"],[14.25,6.8999999999999995,0.0,15.75,7.3,0.5,"stair"],[14.25,6.5,0.0,15.75,6.9,0.25,"stair"],[22.0,2.0,0.0,25.0,6.0,1.5,"platform"],[21.6,4.0,0.0,22.0,6.0,1.25,"stair"],[21.2,4.0,0.0,21.6,6.0,1.0,"stair"],[20.799999999999997,4.0,0.0,21.2,6.0,0.75,"stair"],[20.4,4.0,0.0,20.8,6.0,0.5,"stair"],[20.0,4.0,0.0,20.4,6.0,0.25,"stair"],[19.7,11.0,0.0,20.0,16.0,3.0,"wall"],[23.0,13.7,0.0,26.0,14.0,3.0,"wall"],[26.0,8.5,0.0,27.0,10.0,1.0,"cover"],[20.5,9.0,0.0,22.0,10.0,1.0,"cover"],[17.5,3.5,0.0,18.5,5.0,1.0,"cover"],[22.5,17.0,0.0,24.0,18.0,1.0,"cover"],[14.25,11.5,0.0,15.75,11.9,1.25,"stair"],[14.25,11.9,0.0,15.75,12.3,1.0,"stair"],[14.25,12.3,0.0,15.75,12.7,0.75,"stair"],[14.25,12.7,0.0,15.75,13.100000000000001,0.5,"stair"],[14.25,13.1,0.0,15.75,13.5,0.25,"stair"]]};
const chunkCache=new Map();
async function loadChunk(name,onP){
  if(chunkCache.has(name))return chunkCache.get(name);
  const p=(async()=>{
    const res=await fetch(`keypoints/${name}`);
    if(!res.ok)throw new Error(`Could not load keypoints (${res.status}).`);
    onP?.(.4);
    const u8=new Uint8Array(await res.arrayBuffer());
    if(u8[0]!==0x1f||u8[1]!==0x8b){const doc=JSON.parse(new TextDecoder().decode(u8));const by=new Map();for(const m of doc.matches)by.set(m.match,m);return by}
    const txt=await new Response(new Blob([u8]).stream().pipeThrough(new DecompressionStream("gzip"))).text();
    const doc=JSON.parse(txt);const by=new Map();for(const m of doc.matches)by.set(m.match,m);return by;
  })();
  chunkCache.set(name,p);
  try{return await p}catch(e){chunkCache.delete(name);throw e}
}
const N=8;
function lerpAngle(a,b,t){let d=((b-a+Math.PI*3)%(Math.PI*2))-Math.PI;return a+d*t}
export async function keypointsReplay(file,onP){
  const no=Number(file.slice(3));
  const name=`keypoints_${String(Math.floor(no/10000)*10000).padStart(6,"0")}-${String(Math.floor(no/10000)*10000+9999).padStart(6,"0")}.json.gz`;
  const m=(await loadChunk(name,onP)).get(no);
  if(!m)throw new Error(`No keypoints for match ${no}.`);
  onP?.(.8);
  const S=m.steps,K=m.keysteps,nK=K.length,D2R=Math.PI/180;
  // keypoint lookup: for a (fractional) step, which keypoint pair and blend
  const kpPos=(q)=>[m.pos_cm[q*3]/100,m.pos_cm[q*3+1]/100,m.pos_cm[q*3+2]/100];
  function sample(t,a,outPos,oi,outYaw,yi){
    let j=0;// K is uniform stride except last
    const stride=K[1]-K[0];j=Math.min(Math.floor(t/stride),nK-2);
    const t0=K[j],t1=K[j+1],w=Math.max(0,Math.min(1,(t-t0)/(t1-t0)));
    const p0=kpPos(j*N+a),p1=kpPos((j+1)*N+a);
    const dist=Math.hypot(p1[0]-p0[0],p1[1]-p0[1]);
    const jump=dist>(t1-t0)*0.1*3.5+0.3; // faster than walking = respawn
    for(let c=0;c<3;c++)outPos[oi+c]=jump?(w<1?p0[c]:p1[c]):p0[c]+(p1[c]-p0[c])*w;
    const y0=m.yaw_deg[j*N+a]*D2R,y1=m.yaw_deg[(j+1)*N+a]*D2R;
    outYaw[yi]=jump?(w<1?y0:y1):lerpAngle(y0,y1,w);
  }
  const pos=new Array(S*N*3),yaw=new Array(S*N),pitch=new Array(S*N).fill(0),crouch=new Array(S*N),down=new Array(S*N).fill(0),gun=new Array(S*N).fill(1),radio=new Array(S*N),ts=new Array(S*2);
  for(let s=0;s<S;s++){const j=Math.min(Math.floor(s/(K[1]-K[0])),nK-1);for(let a=0;a<N;a++){const i=s*N+a;sample(s,a,pos,i*3,yaw,i);crouch[i]=m.crouch[j*N+a];radio[i]=String(m.radio[j*N+a]).padStart(4,"0")}}
  const shots=m.shots.map(r=>({step:r[0],shooter:r[1],target:r[2],tag:!!r[3],end:[r[4],r[5],r[6]]}));
  let g=0,p=0;const tagsAt=new Map();
  for(const s of shots){
    for(let k=Math.max(0,s.step-1);k<Math.min(S,s.step+48);k++)gun[k*N+s.shooter]=0;
    if(s.tag&&s.target>=0){for(let k=Math.max(0,s.step-1);k<Math.min(S,s.step+29);k++)down[k*N+s.target]=1;
      if(!tagsAt.has(s.step))tagsAt.set(s.step,[]);tagsAt.get(s.step).push(s)}
  }
  for(let s=0;s<S;s++){for(const t of tagsAt.get(s)||[]){if(m.agents[t.shooter].team==="green"){g+=5;p-=3}else{p+=5;g-=3}}ts[s*2]=g;ts[s*2+1]=p}
  const fps=60,per=6,F=(S-1)*per+1,mpos=new Array(F*N*3),myaw=new Array(F*N),mpitch=new Array(F*N).fill(0);
  for(let f=0;f<F;f++)for(let a=0;a<N;a++)sample(f/per,a,mpos,(f*N+a)*3,myaw,f*N+a);
  const tags=shots.filter(s=>s.tag&&s.target>=0).map(s=>{const team=m.agents[s.shooter].team;return{step:s.step,frame:s.step*per,time_s:s.step*m.dt,shooter:s.shooter,target:s.target,team,color:team==="green"?"#34c759":"#ff5fa2"}});
  const z=(n)=>"A".repeat(Math.ceil(n/3)*4);
  const q=(size,lo,hi)=>({size,range:[lo,hi],data:z(S*N*size)});
  onP?.(.9);
  return{version:5,match:m.match,keypoints:true,aim_rewards:m.aim_rewards,duel_hints:m.duel_hints,trained_matches:m.trained_matches,dt:m.dt,steps:S,arena:ARENA,agents:m.agents,final_scores:m.final_scores,
    frames:{pos,yaw,pitch,crouch,down,gun_ready:gun,radio,team_scores:ts},
    motion:{fps,frames:F,pos:mpos,yaw:myaw,pitch:mpitch},shots,tags,
    network:{heads:[{name:"forward",size:3},{name:"strafe",size:3},{name:"turn",size:5},{name:"pitch",size:3},{name:"crouch",size:2},{name:"fire",size:2},{name:"radio0",size:10},{name:"radio1",size:10},{name:"radio2",size:10},{name:"radio3",size:10}],
      vision:{rows:8,cols:24,data:z(S*N*192)},enc_vision:q(64,0,4),enc_other:q(64,0,4),memory:q(128,-1,1),action_probs:q(58,0,1),value:new Array(S*N).fill(0),
      policy_weights:{shape:[8,128,58],scale:0,data:z(8*128*58)}}};
}
