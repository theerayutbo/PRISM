"""Static page for the unified dashboard. Self-contained, no external resources.

Colours: three categorical slots validated for dark surfaces and colour-vision
deficiency; green is reserved for the sufficiency status and is always paired with text.
"""

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,"><title>PRISM | Unified MPT</title>
<style>
:root{color-scheme:dark;--bg:#101820;--surface:#17232d;--line:#30424c;--grid:#263743;--ink:#e8f1f4;--ink2:#abc0c8;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--good:#66e6b0;--warn:#f3c16d;--bad:#ff8b8b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,sans-serif}
main{max-width:1280px;margin:auto;padding:20px}
header{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
h1{font-size:22px;margin:0}h2{margin:0 0 2px;font-size:15px}small,.dim{color:var(--ink2)}a{color:var(--ink2)}
.panel{border:1px solid var(--line);border-radius:14px;background:var(--surface);padding:14px;min-width:0}
.tag{border:1px solid #57717e;border-radius:20px;padding:4px 10px;font-size:12px}
.seg{display:flex;flex-wrap:wrap;gap:6px;border:0;padding:0;margin:0}.seg legend{font-size:12px;color:var(--ink2);padding:0;margin-bottom:4px}
.seg button{padding:8px 14px;min-height:40px;background:#223440;color:var(--ink);border:1px solid #4e6a77;border-radius:8px;font:inherit;cursor:pointer}
.seg button[aria-pressed=true]{background:var(--ink);color:#101820;border-color:var(--ink);font-weight:600}
button:focus-visible,summary:focus-visible{outline:2px solid var(--s1);outline-offset:2px}
.top{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr) minmax(0,.85fr);gap:14px;margin-top:14px}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin-top:14px}
.status{display:flex;gap:12px;align-items:center;font-size:clamp(20px,2.6vw,28px);font-weight:700}
.lamp{width:22px;height:22px;border-radius:50%;background:var(--warn);flex:none}.lamp.ok{background:var(--good)}.lamp.bad{background:var(--bad)}
ul.crit{list-style:none;margin:10px 0 0;padding:0;display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:4px 14px;font-size:13px}
ul.crit li{display:flex;justify-content:space-between;gap:8px;border-bottom:1px solid var(--grid);padding:3px 0}
ul.crit li span:first-child{white-space:nowrap}ul.crit li>span:last-child{text-align:right}.mark{display:inline-block;width:1.2em}.pass .mark{color:var(--good)}.fail .mark{color:var(--warn)}
dl{display:grid;grid-template-columns:auto 1fr;gap:4px 12px;margin:8px 0 0;font-size:14px}dt{color:var(--ink2)}dd{margin:0;text-align:right;font-variant-numeric:tabular-nums}
svg{display:block;width:100%;height:auto;touch-action:pan-y}svg text{fill:var(--ink2);font:11px system-ui,sans-serif}
.legend{display:flex;flex-wrap:wrap;gap:4px 12px;font-size:12px;color:var(--ink2);min-height:18px}
.key{display:inline-flex;align-items:center;gap:5px}.key i{width:16px;height:0;border-top:2px solid;display:inline-block}.key i.dash{border-top-style:dashed}
.tip{position:fixed;pointer-events:none;background:#0c1319;border:1px solid #57717e;border-radius:8px;padding:6px 9px;font-size:12px;z-index:9;white-space:nowrap}
.wide{grid-column:span 2}ul.plain{margin:8px 0 0;padding-left:18px;font-size:13px}ul.plain li{margin:2px 0}
details{font-size:12px;margin-top:4px}summary{cursor:pointer;color:var(--ink2)}.scroll{overflow:auto;max-height:180px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:2px 6px;text-align:right;border-bottom:1px solid var(--grid)}
.empty{color:var(--ink2);padding:40px 0;text-align:center}
@media(max-width:1000px){.top,.grid{grid-template-columns:1fr 1fr}}@media(max-width:680px){main{padding:12px}.top,.grid{grid-template-columns:1fr}.wide{grid-column:auto}}
</style></head><body><main>
<header><div><h1>PRISM / Unified MPT</h1><small>Adaptive electromagnetic measurement. <a href="/">Frequency scan view</a></small></div>
<span class="tag" id="mode">SYNTHETIC SESSION</span></header>
<div class="top">
<section class="panel" aria-live="polite"><div class="status"><span class="lamp" id="lamp"></span><span id="status">Waiting</span></div>
<p class="dim" id="why" style="margin:6px 0 0"></p><ul class="crit" id="crit"></ul></section>
<section class="panel"><fieldset class="seg" id="seg"><legend>Waveform (restarts the synthetic session)</legend></fieldset>
<h2 style="margin-top:14px">Recommended next</h2><dl id="next"></dl></section>
<section class="panel"><h2>Spatial coverage</h2><small>Accepted positions and recommended next pose, top view</small><div id="map"></div><div class="legend" id="maplegend"></div></section>
</div>
<div class="grid">
<section class="panel"><h2>TX waveform</h2><small>Measured coil current, not the commanded voltage</small><div id="tx"></div></section>
<section class="panel"><h2>RX waveform</h2><small>Referred to the RX coil terminals</small><div id="rx"></div></section>
<section class="panel"><h2>TX spectrum</h2><small>Coil current amplitude</small><div id="specI"></div></section>
<section class="panel"><h2>RX spectrum</h2><small>Coil voltage amplitude</small><div id="specV"></div></section>
<section class="panel"><h2>MPT principal values, real part</h2><small id="mptnote"></small><div id="re"></div></section>
<section class="panel"><h2>MPT principal values, imaginary part</h2><small>exp(+jwt), dissipation is negative</small><div id="im"></div></section>
<section class="panel"><h2>Time-domain decay</h2><small id="decaynote"></small><div id="decay"></div></section>
<section class="panel"><h2>DSRF relaxation spectrum</h2><small id="dsrfnote"></small><div id="dsrf"></div></section>
<section class="panel"><h2>Stated uncertainty</h2><small id="uncnote">Relative to tensor norm</small><div id="unc"></div></section>
<section class="panel wide"><h2>Relaxation rates: what these data can see</h2><small id="idnote"></small><div id="ranges"></div><ul class="plain" id="idreasons"></ul></section>
<section class="panel"><h2>Additional measurements</h2><small id="recnote"></small><ul class="plain" id="recs"></ul></section>
</div>
<p class="dim">Green means every listed numerical criterion holds. It is not a probability that a material or shape is identified correctly, and no physical accuracy is certified. All data on this page are synthetic. No hardware is contacted and no stop command is issued.</p>
</main><div class="tip" id="tip" hidden></div><script>
const el=id=>document.getElementById(id),NS='http://www.w3.org/2000/svg';
const C=['var(--s1)','var(--s2)','var(--s3)'];
const mk=(t,a={},p)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.append(e);return e};
const num=v=>v==null||!isFinite(v)?'–':Math.abs(v)>=1e4&&Math.abs(v)<1e7?Number((v/1e3).toPrecision(3))+'k':Math.abs(v)>=1e4||(Math.abs(v)<1e-2&&v!==0)?v.toExponential(2):Number(v.toPrecision(3)).toString();
const SUP={'-':'⁻',0:'⁰',1:'¹',2:'²',3:'³',4:'⁴',5:'⁵',6:'⁶',7:'⁷',8:'⁸',9:'⁹'};
const pow10=e=>'10'+String(e).split('').map(c=>SUP[c]).join('');
const lab=v=>{const e=Math.floor(Math.log10(v)+1e-9),k=Math.round(v/10**e);return e>=-2&&e<=2?num(v):e>=3&&e<=5?num(v/1e3)+'k':k===1?pow10(e):k+'·'+pow10(e)};
function ticks(lo,hi,log){const o=[];
  if(log){const a=Math.ceil(Math.log10(lo)-1e-9),b=Math.floor(Math.log10(hi)+1e-9),s=Math.max(1,Math.ceil((b-a+1)/5));
    if(b-a>=2){for(let e=a;e<=b;e+=s)o.push(10**e);return o}
    for(let e=a-1;e<=b;e++)for(const k of b>a?[1,3]:[1,2,5]){const v=k*10**e;if(v>=lo*(1-1e-9)&&v<=hi*(1+1e-9))o.push(v)}return o}
  const span=hi-lo,raw=span/4,m=10**Math.floor(Math.log10(raw)),s=[1,2,5,10].map(k=>k*m).find(k=>k>=raw)||raw;
  for(let v=Math.ceil(lo/s)*s;v<=hi+1e-9*span;v+=s)o.push(Math.abs(v)<1e-9*span?0:v);return o}
function chart(id,o){const host=el(id);host.replaceChildren();
  const all=o.series.filter(s=>s.x.length);if(!all.length){const d=document.createElement('div');d.className='empty';d.textContent=o.empty||'Not enough data yet';host.append(d);return}
  const W=380,H=226,L=52,R=10,T=20,B=34;let xs=all.flatMap(s=>s.x),ys=all.flatMap(s=>s.y);
  if(o.xlog)xs=xs.filter(v=>v>0);if(o.ylog)ys=ys.filter(v=>v>0);if(!xs.length||!ys.length)return;
  let x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
  if(x0===x1){x0*=.9;x1=x1*1.1||1}if(o.zero){y0=Math.min(0,y0);y1=Math.max(0,y1)}
  if(o.ylog){y0=Math.max(y0,y1*(o.floor||1e-5))*.7;y1*=1.2}if(y0===y1){y0-=1;y1+=1}
  if(!o.ylog){const p=.06*(y1-y0);if(!(o.zero&&y0===0))y0-=p;y1+=p}
  const lx=v=>o.xlog?Math.log10(v):v,ly=v=>o.ylog?Math.log10(Math.max(v,y0)):v;
  const X=v=>L+(lx(v)-lx(x0))/(lx(x1)-lx(x0))*(W-L-R),Y=v=>H-B-(ly(v)-ly(y0))/(ly(y1)-ly(y0))*(H-T-B);
  const s=mk('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':o.title+'. '+o.series.map(q=>q.name).join(', ')});
  for(const t of ticks(y0,y1,o.ylog)){mk('line',{x1:L,x2:W-R,y1:Y(t),y2:Y(t),stroke:'var(--grid)'},s);const q=mk('text',{x:L-6,y:Y(t)+4,'text-anchor':'end'},s);q.textContent=o.ylog?lab(t):num(t)}
  for(const t of ticks(x0,x1,o.xlog)){mk('line',{x1:X(t),x2:X(t),y1:H-B,y2:H-B+4,stroke:'var(--line)'},s);const q=mk('text',{x:X(t),y:H-B+16,'text-anchor':'middle'},s);q.textContent=o.xlog?lab(t):num(t)}
  mk('line',{x1:L,x2:W-R,y1:H-B,y2:H-B,stroke:'var(--line)'},s);
  const xl=mk('text',{x:(L+W-R)/2,y:H-3,'text-anchor':'middle'},s);xl.textContent=o.xlabel;
  const yl=mk('text',{x:L-6,y:11,'text-anchor':'end'},s);yl.textContent=o.ylabel;
  for(const q of all){const ok=q.x.map((v,i)=>[v,q.y[i]]).filter(([a,b])=>(!o.xlog||a>0)&&(!o.ylog||b>=y0));
    if(q.band){const up=ok.map(([a,b],i)=>`${X(a)},${Y(b+q.band[i])}`),dn=ok.map(([a,b],i)=>`${X(a)},${Y(b-q.band[i])}`).reverse();mk('polygon',{points:up.concat(dn).join(' '),fill:q.color,opacity:.18},s)}
    if(o.stems){for(const[a,b]of ok){mk('line',{x1:X(a),x2:X(a),y1:Y(o.ylog?y0:0),y2:Y(b),stroke:q.color,'stroke-width':2},s);mk('circle',{cx:X(a),cy:Y(b),r:3,fill:q.color},s)}}
    else if(q.dots){for(const[a,b]of ok)mk('circle',{cx:X(a),cy:Y(b),r:4,fill:q.color,stroke:'var(--surface)','stroke-width':2},s)}
    else mk('polyline',{points:ok.map(([a,b])=>`${X(a)},${Y(b)}`).join(' '),fill:'none',stroke:q.color,'stroke-width':q.dash?1.5:2,'stroke-dasharray':q.dash?'5 4':'none','stroke-linejoin':'round'},s)}
  const cross=mk('line',{y1:T,y2:H-B,stroke:'var(--ink2)',opacity:0},s);
  s.onpointermove=e=>{const b=s.getBoundingClientRect(),px=(e.clientX-b.left)/b.width*W;let best=null;
    for(const q of all)q.x.forEach((v,i)=>{if(o.xlog&&!(v>0))return;const d=Math.abs(X(v)-px);if(!best||d<best.d)best={d,v}});
    if(!best)return;cross.setAttribute('x1',X(best.v));cross.setAttribute('x2',X(best.v));cross.setAttribute('opacity',.6);
    const tip=el('tip');tip.replaceChildren();const h=document.createElement('b');h.textContent=num(best.v)+' '+o.xunit;tip.append(h);
    for(const q of all){let j=0;q.x.forEach((v,i)=>{if(Math.abs(lx(v)-lx(best.v))<Math.abs(lx(q.x[j])-lx(best.v)))j=i});const r=document.createElement('div');r.textContent=q.name+': '+num(q.y[j])+' '+o.yunit;tip.append(r)}
    tip.hidden=false;tip.style.left=Math.min(e.clientX+14,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=Math.min(e.clientY+14,innerHeight-tip.offsetHeight-8)+'px'};
  s.onpointerleave=()=>{el('tip').hidden=true;cross.setAttribute('opacity',0)};host.append(s);
  if(all.length>1){const lg=document.createElement('div');lg.className='legend';for(const q of all){if(q.dots)continue;const k=document.createElement('span');k.className='key';const i=document.createElement('i');i.style.borderColor=q.color;if(q.dash)i.className='dash';k.append(i,q.name);lg.append(k)}host.append(lg)}
  const d=document.createElement('details');d.open=!!open[id];d.ontoggle=()=>open[id]=d.open;const sm=document.createElement('summary');sm.textContent='Table';d.append(sm);
  const w=document.createElement('div');w.className='scroll';const t=document.createElement('table');const hr=t.insertRow();
  for(const c of[o.xlabel,...all.map(q=>q.name)]){const th=document.createElement('th');th.textContent=c;hr.append(th)}
  const base=all[0],step=Math.max(1,Math.ceil(base.x.length/40));for(let i=0;i<base.x.length;i+=step){const r=t.insertRow();r.insertCell().textContent=num(base.x[i]);for(const q of all)r.insertCell().textContent=q.x.length===base.x.length?num(q.y[i]):''}
  w.append(t);d.append(w);host.append(d)}
const open={};
function map(d){const host=el('map');host.replaceChildren();const s=mk('svg',{viewBox:'-60 -60 120 120',role:'img','aria-label':'Accepted probe positions'},host);
  for(const r of[15,30,45])mk('circle',{cx:0,cy:0,r,fill:'none',stroke:'var(--grid)'},s);
  for(const p of d.points||[]){mk('circle',{cx:p.position_m[0]*1e3,cy:-p.position_m[1]*1e3,r:2.4,fill:'var(--s1)',stroke:'var(--surface)','stroke-width':.8},s)}
  const n=d.recommendation;if(n){const x=n.position_m[0]*1e3,y=-n.position_m[1]*1e3;mk('path',{d:`M${x-4} ${y}H${x+4}M${x} ${y-4}V${y+4}`,stroke:'var(--ink)','stroke-width':1.4},s);mk('circle',{cx:x,cy:y,r:5,fill:'none',stroke:'var(--ink)'},s)}
  mk('rect',{x:-2.5,y:-2.5,width:5,height:5,fill:'none',stroke:'var(--ink2)'},s);
  el('maplegend').textContent=(d.coverage?`Direction coverage ${num(d.coverage.direction)} · ${d.poses} poses · span ${d.coverage.span_mm.map(v=>Math.round(v)).join(' × ')} mm. `:'')+'Dot: accepted. Cross: recommended. Square: object. Rings 15 mm.'}
const LABEL={poses:'Poses',rank:'Rank',condition:'Condition',residual:'Fit residual',holdout:'Holdout residual',uncertainty:'Uncertainty',stability:'Stability',coverage:'Coverage',identifiability:'Identifiability',signal:'Signal warnings'};
const idtext=v=>v==null?'not assessed':typeof v==='string'?v:'absolute: '+(v.absolute||'–').replaceAll('_',' ');
const rate=v=>num(v)+' rad/s';
function ranges(q){const host=el('ranges');host.replaceChildren();const u=el('idreasons');u.replaceChildren();
  if(!q){el('idnote').textContent='';const d=document.createElement('div');d.className='empty';d.textContent='Not assessed yet';host.append(d);return}
  if(q.failed){el('idnote').textContent=`The assessment failed at ${q.poses} poses: ${String(q.error).replace(/\.+$/,'')}. Nothing is identified.`;const d=document.createElement('div');d.className='empty';d.textContent='Assessment failed';host.append(d);return}
  el('idnote').textContent='Unobservable means not excluded by these data. It does not mean absent.'+(q.stale?` Assessed at ${q.poses} poses, before the latest data.`:` Assessed at ${q.poses} poses.`);
  const ob=q.observable_rad_s,sl=q.unobservable_slow_rad_s,fa=q.unobservable_fast_rad_s,ex=q.excluded_below_rad_s;
  const known=[ob&&ob[0],ob&&ob[1],sl&&sl[0],sl&&sl[1],fa&&fa[0],ex].filter(v=>v>0&&isFinite(v));if(!known.length)return;
  const lo=Math.min(...known)/10,hi=Math.max(...known)*10,W=780,H=86,L=10,R=10;
  const X=v=>L+(Math.log10(Math.min(Math.max(v,lo),hi))-Math.log10(lo))/(Math.log10(hi)-Math.log10(lo))*(W-L-R);
  const s=mk('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':'Relaxation rate ranges'},host);
  const defs=mk('defs',{},s);const pat=mk('pattern',{id:'hatch',width:7,height:7,patternTransform:'rotate(45)',patternUnits:'userSpaceOnUse'},defs);mk('line',{x1:0,y1:0,x2:0,y2:7,stroke:'var(--ink2)','stroke-width':2},pat);
  const seg=(a,b,fill,name,extra={})=>{if(!(b>a))return;const x=X(a),w=Math.max(X(b)-x-2,1);const g=mk('rect',{x,y:16,width:w,height:26,rx:3,fill,...extra},s);mk('title',{},g).textContent=name};
  if(ex)seg(lo,ex,'none','Excluded by the stated object: slower than '+rate(ex),{stroke:'var(--line)'});
  if(sl)seg(sl[0]>0?sl[0]:lo,sl[1],'url(#hatch)','Possible but not observable, slow');
  if(ob)seg(ob[0],ob[1],'var(--s1)','Observable');
  if(fa)seg(fa[0],hi,'url(#hatch)','Not observable, fast',{opacity:.55});
  for(const t of ticks(lo,hi,true)){mk('line',{x1:X(t),x2:X(t),y1:44,y2:49,stroke:'var(--line)'},s);const q2=mk('text',{x:X(t),y:62,'text-anchor':'middle'},s);q2.textContent=lab(t)}
  const xl=mk('text',{x:W/2,y:80,'text-anchor':'middle'},s);xl.textContent='relaxation rate (rad/s)';
  const add=t=>{const l=document.createElement('li');l.textContent=t;u.append(l)};
  add('Observable (solid): '+(ob?rate(ob[0])+' to '+rate(ob[1]):'none'));
  add('Possible but unobservable, slow side (hatched): '+(sl?(sl[0]>0?rate(sl[0]):'no lower limit')+' to '+rate(sl[1]):'none'));
  add('Unobservable, fast side (hatched): above '+(fa?rate(fa[0]):'–'));
  add('Excluded by the stated object (outline): '+(ex?'below '+rate(ex):'nothing, no valid object prior'));
  const pb=q.physics_bound;if(pb){add(`Slowest mode bound ${rate(pb.lower_hard)}; 5 to 95 % ${num(pb.lower_percentiles.p5)} to ${rate(pb.lower_percentiles.p95)}; holds with at least ${num(100*pb.confidence)} % if the statement is right; weakest input: ${pb.weakest_input}`);
    const f=pb.plausible_slowest;if(f&&f.fem_rad_s)add(`Slowest rates of similar FEM objects (${f.fem_status}): ${num(f.fem_rad_s[0])} to ${rate(f.fem_rad_s[1])}`)}
  for(const t of q.reasons)add(t);for(const f of(q.validator?q.validator.flags:[]))add('Validator: '+f.replaceAll('_',' ').toLowerCase())}
function recs(d){const u=el('recs'),q=(d.panels||{}).identifiability;u.replaceChildren();const list=d.followups||(q&&q.recommendations)||[];
  el('recnote').textContent=list.length?(d.followups?'Predicted effect on this bench, best case':'Advisory, not yet evaluated on the bench model'):'None needed, or nothing assessed yet';
  for(const r of list){const l=document.createElement('li'),p=r.predicted;const set=r.settings||{};
    const bits=[set.width_s&&'pulse '+num(1e3*set.width_s)+' ms',set.last_gate_s&&'last gate '+num(1e3*set.last_gate_s)+' ms',set.frequencies_hz&&num(set.frequencies_hz[0])+' to '+num(set.frequencies_hz[set.frequencies_hz.length-1])+' Hz'].filter(Boolean).join(', ');
    l.textContent=r.kind.replaceAll('_',' ')+(bits?': '+bits:'')+'. '+r.why[0].toUpperCase()+r.why.slice(1)+'.'+(r.blocked_by&&r.blocked_by.length?' Limited: '+r.blocked_by.join('; ')+'.':'')+(p?(p.resolves?' Predicted to resolve it.':' Predicted not to resolve it.'):'');u.append(l)}}
function row(dl,k,v){const a=document.createElement('dt'),b=document.createElement('dd');a.textContent=k;b.textContent=v;dl.append(a,b)}
function render(d){const q=d.sufficiency,real=d.mode==='mock'&&d.synthetic_only===true,ok=!!(real&&q&&q.sufficient&&d.decision.action==='STOP_SUFFICIENT'),bad=['STOP_ERROR','REVIEW'].includes(d.decision.action);
  el('lamp').className='lamp'+(ok?' ok':bad?' bad':'');
  el('status').textContent=ok?'Sufficient: criteria met':bad?(d.decision.action==='REVIEW'?'Review before continuing':'Session error'):d.decision.action==='STOP_BUDGET'?'Stopped: budget used, criteria not met':'Keep measuring';
  el('mode').textContent=real?'SYNTHETIC SESSION':'UNKNOWN SOURCE, NOT ACCEPTED';
  el('why').textContent=d.decision.action==='STOP_ERROR'?'Session error: '+d.decision.reason+'. Panels show the last complete state.':d.decision.action==='REVIEW'?'Reason: '+d.decision.reason.replaceAll('_',' ')+'.':q?`${q.passed} of ${q.total} criteria met. ${d.object} (${d.object_source}). ${d.method||''}`:'Collecting the first pose';
  const u=el('crit');u.replaceChildren();if(q)for(const k in q.criteria){const c=q.criteria[k],l=document.createElement('li');l.className=c.pass?'pass':'fail';l.title=c.meaning;
    const a=document.createElement('span');const m=document.createElement('span');m.className='mark';m.textContent=c.pass?'✓':'•';a.append(m,LABEL[k]);
    const b=document.createElement('span');const val=Array.isArray(c.value)?(c.value.length?c.value.join(', '):'none seen'+(c.untested&&c.untested.length?'; cannot test: '+c.untested.join(', '):'')):k==='stability'?`${num(c.value)} (${c.streak??0}/${c.required??'–'})`:k==='identifiability'?idtext(c.value):num(c.value);
    b.textContent=val+(Array.isArray(c.limit)||c.limit==null?'':' / '+num(c.limit));l.append(a,b);u.append(l)}
  const sg=el('seg');if(sg.children.length===1)for(const w of d.selections){const b=document.createElement('button');b.type='button';b.textContent=w[0].toUpperCase()+w.slice(1);b.dataset.w=w;b.onclick=()=>fetch('/unified/select?waveform='+w,{method:'POST',headers:{'X-PRISM':'1'}}).then(tick);sg.append(b)}
  for(const b of sg.querySelectorAll('button'))b.setAttribute('aria-pressed',b.dataset.w===d.selection);
  const n=el('next'),r=d.recommendation;n.replaceChildren();
  if(r){row(n,'Waveform',r.waveform);row(n,'Pose x, y, z',r.position_m.map(v=>(v*1e3).toFixed(0)).join(', ')+' mm');row(n,'Information gain',num(r.information_gain_nats)+' nats');row(n,'Acquisition',num(r.time_s)+' s')}else row(n,'Decision',d.decision.action.replaceAll('_',' ').toLowerCase());
  row(n,'In use',d.active_waveform||'–');if(d.plan){row(n,'Model-predicted error',num(100*d.plan.expected_relative_error)+' %');row(n,'Excitation so far',num(d.plan.time_s)+' s, '+num(d.plan.energy_j)+' J')}
  row(n,'Control','advisory only');map(d);
  const P=d.panels||{},ser=(x,ys,ex={},st)=>ys.map((y,i)=>({name:'Principal '+(i+1)+(st&&st[i]!=='identified'?' ('+st[i]+')':''),x,y,color:C[i],...ex}));
  chart('tx',{title:'TX current',series:P.tx?[{name:'TX current',x:P.tx.t,y:P.tx.y,color:C[0]}]:[],xlabel:'time (ms)',ylabel:'mA',xunit:'ms',yunit:'mA'});
  chart('rx',{title:'RX voltage',series:P.rx?[{name:'RX voltage',x:P.rx.t,y:P.rx.y,color:C[0]}]:[],xlabel:'time (ms)',ylabel:'µV',xunit:'ms',yunit:'µV'});
  const S=P.spectrum,sp=(id,key,unit)=>chart(id,{title:key,series:S?[{name:unit,x:S.x,y:S[key],color:C[0]}]:[],xlog:1,ylog:1,stems:S&&S.lines,floor:1e-4,xlabel:'frequency (Hz)',ylabel:unit,xunit:'Hz',yunit:unit});
  sp('specI','current_a','A');sp('specV','rx_v','V');
  const M=P.mpt,F=P.reference;el('mptnote').textContent=P.mpt_refused?'Not shown: '+P.mpt_refused:M?(F?`${F.label}, dashed. Median difference ${num(100*F.median_relative_error)} %`:'')+(M.common_frame_supported?'':' Axes rotate with frequency.')+(P.result.assumption?' Assumes '+P.result.assumption+'.':'')+(M.interval_half_width_pct!=null?' Interval with every allowed relaxation: up to ± '+num(M.interval_half_width_pct)+' %.':''):'';
  for(const[id,k]of[['re','re'],['im','im']])chart(id,{title:'MPT '+k,series:M?[...ser(M.x,M[k],{},M.axis_status).map(s=>({...s,band:M.std})),...(F?ser(M.x,F[k],{dash:1}).map((s,i)=>({...s,name:'Ref '+(i+1)})):[]),...(M.points_x.length?M['points_'+k].map((y,i)=>({name:'Point '+(i+1),x:M.points_x,y,color:C[i],dots:1})):[])]:[],xlog:1,xlabel:'frequency (Hz)',ylabel:'cm³',xunit:'Hz',yunit:'cm³',empty:P.mpt_refused?'Not identified by these data':undefined});
  const D=P.decay;const I=P.identifiability,tb=I&&!I.failed&&I.bands_rad_s.step_decay;el('decaynote').textContent=D?(D.measured?'Reconstructed from pulse gates, step-off equivalent.':'Predicted from the measured spectrum, step-off equivalent.')+(I&&I.failed?' The assessment failed; a conditional estimate.':I&&!I.stale?(tb?` Identified from ${num(1e6*tb[0])} to ${num(1e6*tb[1])} µs; a conditional estimate elsewhere.`:' Not identified at any time; a conditional estimate.'):' Not assessed at this pose.'):'';
  chart('decay',{title:'Decay',series:D?ser(D.x,D.y):[],xlog:1,ylog:1,floor:1e-4,xlabel:'time after turn-off (µs)',ylabel:'cm³/s',xunit:'µs',yunit:'cm³/s'});
  const Z=P.dsrf;el('dsrfnote').textContent=Z?Z.note:'';const zs=Z?Z.zeta.map((z,i)=>({z,a:Z.amplitude[i],ok:!!Z.status&&Z.status[i]==='observable'})):[],zp=(k,n,c)=>({name:n,x:zs.filter(q=>q.ok===k).map(q=>q.z),y:zs.filter(q=>q.ok===k).map(q=>q.a),color:c});
  chart('dsrf',{title:'DSRF',series:Z?[zp(true,'In the observable range',C[0]),zp(false,Z&&!Z.status?'Not assessed at this pose':'Outside it, not a measurement',"var(--ink2)")]:[],xlog:1,stems:1,zero:1,xlabel:'relaxation rate (rad/s)',ylabel:'cm³',xunit:'rad/s',yunit:'cm³'});
  ranges(P.identifiability);recs(d);
  const U=P.uncertainty;el('uncnote').textContent='Relative to tensor norm'+(U?'. Covers '+U.covers:'');chart('unc',{title:'Uncertainty',series:U?[{name:'Relative std',x:U.x,y:U.relative_pct,color:C[0]}]:[],xlog:1,zero:1,xlabel:U&&U.axis==='us'?'time (µs)':'frequency (Hz)',ylabel:'%',xunit:U&&U.axis==='us'?'µs':'Hz',yunit:'%'})}
let busy=false,last='';async function tick(){if(busy)return;busy=true;try{const r=await fetch('/unified/state',{cache:'no-store',signal:AbortSignal.timeout(4000)});if(!r.ok)throw 0;const t=await r.text();if(t!==last){last=t;render(JSON.parse(t))}}catch(e){last='';el('lamp').className='lamp bad';el('status').textContent='Connection unavailable';el('why').textContent='The last result is no longer current.'}finally{busy=false}}
tick();setInterval(tick,700);
</script></body></html>"""
