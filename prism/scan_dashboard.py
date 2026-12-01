"""Local fingerprint-style scan dashboard: synthetic demo or recorded replay.

`--unified` adds the multi-waveform view at /unified, driven by a synthetic session.
No hardware activation, no remote endpoints and no live timing claims.
"""
import argparse
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
from urllib.parse import parse_qs,urlsplit

import numpy as np

from .scan_monitor import ScanMonitor
from .adaptive_frequency import FrequencyScheduler
from .reference_bank import load_bank
from .unified_page import HTML as UNIFIED_HTML


def demo_rows(frequencies):
    """Synthetic dipole-field observations, NOT experimental or FEM data."""
    rng=np.random.default_rng(41)
    truth=np.array([2,3,4,.1,.2,.3])*1e-6*(1+.2j)
    for i in range(80):
        r=.015+.00065*i
        theta=i*2.39996323
        p=np.array([r*np.cos(theta),r*np.sin(theta),.035])
        d=-p
        h=(3*d*d[2]/np.dot(d,d)-np.array([0,0,1]))/np.linalg.norm(d)**3*1e-5
        x,y,z=h
        a=np.array([x*x,y*y,z*z,2*x*y,2*x*z,2*y*z])
        for f in frequencies:
            sigma=1e-9
            obs=a@truth*(1+.1*np.log10(f/frequencies[0]))+sigma*(rng.normal()+1j*rng.normal())
            yield {"schema_version":"1.0","mode":"mock","observation_id":f"{i}:{f}",
                   "frequency_hz":f,"spatial_group":str(i),"role":"holdout" if i%4==0 else "fit",
                   "design_row":a.tolist(),"observation":[float(obs.real),float(obs.imag)],
                   "component_sigma":sigma,"position_table_m":p.tolist(),
                   **{k:True for k in ("signal_ok","pose_ok","timing_ok","background_ok","calibration_ok","field_model_ok")}}


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PRISM | AI-AMPT</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101820;color:#e8f1f4;font:16px system-ui,sans-serif}
main{max-width:1000px;margin:auto;padding:24px}header{display:flex;justify-content:space-between;align-items:center}
h1{font-size:24px;margin:0}small{color:#abc0c8}h2{margin:0;font-size:19px}
.panel{border:1px solid #30424c;border-radius:18px;background:#17232d;padding:20px;margin-top:16px}
.status{font-size:clamp(23px,4vw,34px);font-weight:700;color:#f3c16d}.ok{color:#66e6b0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
canvas{width:100%;aspect-ratio:1;border-radius:12px;background:#111c25;display:block}
.track{height:8px;border-radius:8px;background:#34444e;margin:12px 0;overflow:hidden}.bar{height:100%;background:#5da5f1;width:0%;transition:width .2s}
.freq{display:flex;justify-content:space-between;gap:12px;padding:10px 0;border-bottom:1px solid #34444e}
.tag{border:1px solid #57717e;border-radius:20px;padding:5px 10px;font-size:12px}
button{padding:10px 18px;background:#263d49;color:white;border:1px solid #4e6a77;border-radius:8px;font:inherit;cursor:pointer}
p{line-height:1.5}.dim{color:#abc0c8}.metric{font-size:24px;font-weight:bold}
@media(max-width:700px){main{padding:12px}.grid{grid-template-columns:1fr}}
</style></head><body><main><header><div><h1>PRISM / AI-AMPT</h1><small>Adaptive electromagnetic measurement</small></div><span class="tag" id="mode">OFFLINE</span></header>
<section class="panel" aria-live="polite"><div id="status" class="status">Keep scanning</div><p id="instruction">Move the probe around the specimen to collect diverse field directions.</p><div class="track"><div id="progress" class="bar"></div></div><small id="coverage"></small><p id="next" class="dim"></p></section>
<div class="grid"><section class="panel"><h2>Measurement map</h2><p class="dim">Accepted XY positions, not a fingerprint image</p><canvas id="map" width="600" height="600" aria-label="Accepted measurement positions"></canvas><p class="dim">Blue: inversion fit · amber: monitoring holdout</p></section>
<section class="panel"><h2>Frequency quality</h2><div id="frequencies"></div><p>Accepted <span class="metric" id="accepted">0</span> · Rejected <span class="metric" id="rejected">0</span></p><small id="reason"></small><p><button id="pause">Pause replay</button></p></section></div>
<p class="dim">Green means numerical sufficiency under configured thresholds only. No physical accuracy or material identity is certified. No hardware stop command is issued.</p>
</main><script>
const el=id=>document.getElementById(id);
let paused=false,busy=false;
el('pause').onclick=()=>{paused=!paused;el('pause').textContent=paused?'Resume replay':'Pause replay'};
function render(d){
  const passed=d.status==='NUMERICAL_PASS'&&(!d.terminal||d.next_action?.action==='STOP_NUMERICAL_PASS');
  el('mode').textContent=d.mode==='mock'?'SYNTHETIC DEMO':'RECORDED REPLAY';
  el('status').textContent=d.next_action?.action==='STOP_UNCONFIRMED'?'Stop unconfirmed — inspect instrument':passed?'Numerical quality passed':d.waiting_for_producer?'Waiting for mock producer':d.terminal?'Session ended — review result':d.source_exhausted?'Replay ended — review data':'Keep scanning';
  el('status').className='status'+(passed?' ok':'');
  const bad=d.frequencies.find(f=>f.status==='INVESTIGATE_REFERENCE'||f.status==='CHECK_MEASUREMENT'||f.status==='REFERENCE_REQUIRED');
  el('instruction').textContent=passed?'Enough data for numerical inversion. Review calibration and independent validation before accepting physical results.':bad?'Check measurement quality or simulation assumptions before adding data.':'Sweep across different radii and angles. Add independent observations at frequencies that have not passed.';
  el('progress').style.width=(100*d.frequency_pass_count/d.frequency_count)+'%';
  el('progress').style.background=passed?'#66e6b0':'#5da5f1';
  el('coverage').textContent=d.frequency_pass_count+' / '+d.frequency_count+' frequency gates passed (not confidence %)';
  const next=d.next_action;
  el('next').textContent=next.action==='MEASURE'?'Suggested frequency: '+(next.frequency_hz/1e6).toFixed(3)+' MHz · '+next.reason.replaceAll('_',' '):next.action==='REVIEW'?'Review required before further measurement':next.action==='STOP_BUDGET'?'Attempt or time budget exhausted':next.action==='STOP_NUMERICAL_PASS'?'All numerical frequency gates passed':next.action.replaceAll('_',' ');
  el('accepted').textContent=d.accepted;el('rejected').textContent=d.rejected;
  el('reason').textContent=Object.entries(d.rejection_reasons).map(([k,v])=>k+': '+v).join(' · ');
  const list=el('frequencies');list.replaceChildren();
  for(const f of d.frequencies){const r=document.createElement('div');r.className='freq';
    const a=document.createElement('span');a.textContent=(f.frequency_hz/1e6).toFixed(3)+' MHz · rank '+f.rank+'/6';
    const b=document.createElement('span');b.textContent=f.status.replaceAll('_',' ')+' · '+f.fit_count+'/'+f.holdout_count+(f.reference?' · '+f.reference.status.replaceAll('_',' '):'');
    if(f.status==='NUMERICAL_PASS')b.className='ok';r.append(a,b);list.append(r);}
  const c=el('map'),ctx=c.getContext('2d'),w=c.width,h=c.height;
  ctx.clearRect(0,0,w,h);ctx.strokeStyle='#2a4352';ctx.lineWidth=1;
  for(let r=60;r<=240;r+=60){ctx.beginPath();ctx.arc(w/2,h/2,r,0,2*Math.PI);ctx.stroke()}
  const max=Math.max(.065,...d.points.map(p=>Math.hypot(...p.position_m.slice(0,2))));
  for(const p of d.points){const x=w/2+p.position_m[0]/max*250,y=h/2-p.position_m[1]/max*250;
    ctx.fillStyle=p.role==='fit'?(passed?'#66e6b0':'#5da5f1'):'#f3c16d';ctx.beginPath();ctx.arc(x,y,5,0,2*Math.PI);ctx.fill();}
  ctx.fillStyle='#e8f1f4';ctx.beginPath();ctx.arc(w/2,h/2,5,0,2*Math.PI);ctx.fill();
}
async function tick(){if(paused||busy)return;busy=true;try{const r=await fetch('/state',{cache:'no-store'});if(!r.ok)throw Error('state');render(await r.json())}catch(e){el('status').textContent='Replay connection unavailable'}finally{busy=false}}
tick();setInterval(tick,300);
</script></body></html>"""


def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group()
    source.add_argument("--replay",help="JSONL of prequalified replay observations")
    source.add_argument("--mock-replay",help="JSONL from synthetic MCP integration")
    source.add_argument("--mock-follow",help="Follow append-only synthetic observation JSONL")
    source.add_argument("--session-dir",help="Read state from a local adaptive mock producer")
    p.add_argument("--reference-bank",help="Converted reference bank JSON")
    p.add_argument("--require-reference",action="store_true")
    p.add_argument("--frequencies",nargs="+",type=int,default=[100000,1000000,13560000])
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--unified",action="store_true",help="Serve the unified MPT view at /unified (synthetic session)")
    p.add_argument("--unified-waveform",choices=["sine","pulse","multisine","chirp","auto"],default="auto")
    p.add_argument("--unified-object",default="synthetic_anisotropic")
    p.add_argument("--unified-object-prior",help="JSON file with the stated object limits (prism.relaxation_bounds.ObjectPrior)")
    p.add_argument("--mpt-calculator",help="MPT-Calculator checkout, enables --unified-object fem_dualbar")
    args=p.parse_args()
    mode="replay" if args.replay else "mock"
    session_dir=Path(args.session_dir).resolve() if args.session_dir else None
    if args.require_reference and not args.reference_bank:
        p.error("--require-reference needs --reference-bank")
    monitor=ScanMonitor(args.frequencies,mode=mode,
        references=load_bank(args.reference_bank) if args.reference_bank else [],
        require_reference=args.require_reference)
    scheduler=FrequencyScheduler(args.frequencies)
    follow_path=Path(args.mock_follow) if args.mock_follow else None
    offset=0
    if args.replay or args.mock_replay:
        path=Path(args.replay or args.mock_replay)
        if path.stat().st_size>10_000_000:
            raise ValueError("replay file too large")
        rows=iter(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    elif follow_path is None:
        rows=iter(demo_rows(args.frequencies))
    else:
        rows=iter(())
    exhausted=False
    last=0.0
    state_lock=threading.Lock()  # the v0.1 replay state is shared by request threads
    runner=None
    if args.unified:
        from .unified_session import SessionRunner
        prior=None
        if args.unified_object_prior:
            from .relaxation_bounds import ObjectPrior
            path=Path(args.unified_object_prior)
            if path.stat().st_size>100_000:
                raise ValueError("object prior file too large")
            prior=ObjectPrior.from_dict(json.loads(path.read_text()))
        runner=SessionRunner(waveform=args.unified_waveform,object_name=args.unified_object,
                             fem_root=args.mpt_calculator,object_prior=prior).start()
    class Handler(BaseHTTPRequestHandler):
        timeout=10  # an idle connection must not block the single-threaded server
        def local_host(self):
            # Refuse foreign Host headers on the new routes (DNS rebinding).
            return self.headers.get("Host") in {f"127.0.0.1:{args.port}",f"localhost:{args.port}"}
        def do_POST(self):
            if runner is not None and not self.local_host():
                self.send_error(403);return
            try:
                url=urlsplit(self.path)
            except ValueError:
                self.send_error(400);return
            # Custom header: a cross-site form cannot set it, so it cannot restart the session.
            if runner is None or url.path!="/unified/select" or self.headers.get("X-PRISM")!="1":
                self.send_error(404);return
            try:
                runner.select(parse_qs(url.query).get("waveform",[""])[0])
            except ValueError:
                self.send_error(400);return
            self.send_response(204);self.end_headers()
        def do_GET(self):
            with state_lock:
                reply=self.build_reply()
            if reply is None:
                return
            typ,body=reply
            self.send_response(200)
            self.send_header("Content-Type",typ)
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def build_reply(self):
            nonlocal exhausted,last,offset
            if self.path.startswith("/unified") and runner is not None and not self.local_host():
                self.send_error(403);return
            if self.path=="/unified" and runner is not None:
                body=UNIFIED_HTML.encode();typ="text/html; charset=utf-8"
            elif self.path=="/unified/state" and runner is not None:
                body=json.dumps(runner.state(),allow_nan=False).encode();typ="application/json"
            elif self.path=="/":
                body=HTML.encode();typ="text/html; charset=utf-8"
            elif self.path=="/state" and session_dir is not None:
                state_path=session_dir/"state.json"
                if state_path.is_file():
                    state=json.loads(state_path.read_text())
                    if state.get("mode")!="mock":
                        self.send_error(403);return
                    body=json.dumps(state,allow_nan=False).encode()
                else:
                    state=monitor.snapshot()
                    body=json.dumps(dict(state,terminal=False,waiting_for_producer=True,
                        next_action=scheduler.recommend(state)),allow_nan=False).encode()
                typ="application/json"
            elif self.path=="/state":
                now=time.monotonic()
                if not exhausted and now-last>=.25 and monitor.snapshot()["status"]!="NUMERICAL_PASS":
                    batch=[]
                    if follow_path is not None:
                        if follow_path.exists():
                            if follow_path.stat().st_size>10_000_000 or follow_path.stat().st_size<offset:
                                exhausted=True
                                monitor.reject("follow_size_or_truncation")
                            else:
                                with follow_path.open("rb") as stream:
                                    stream.seek(offset)
                                    for _ in range(32):
                                        line=stream.readline(65537)
                                        if len(line)>65536:
                                            exhausted=True
                                            monitor.reject("follow_line_too_large")
                                            break
                                        if not line.endswith(b"\n"):
                                            break
                                        offset=stream.tell()
                                        try:
                                            batch.append(json.loads(line))
                                        except (ValueError,UnicodeError):
                                            monitor.reject("invalid_follow_json")
                    else:
                        for _ in args.frequencies:
                            try: batch.append(next(rows))
                            except StopIteration: exhausted=True;break
                    for row in batch:
                        if not isinstance(row,dict):
                            monitor.reject("invalid_observation")
                            continue
                        f=row.get("frequency_hz")
                        if isinstance(f,int) and f in scheduler.attempts:
                            if scheduler.attempts[f]<scheduler.max_attempts_per_frequency:
                                scheduler.record_attempt(f)
                        monitor.ingest(row)
                    last=now
                state=monitor.snapshot()
                body=json.dumps(dict(state,source_exhausted=exhausted,
                    next_action=scheduler.recommend(state)),allow_nan=False).encode()
                typ="application/json"
            else:
                self.send_error(404);return
            return typ,body
        def log_message(self,*args):
            pass
    with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
        print(f"PRISM {mode} dashboard: http://127.0.0.1:{args.port}",flush=True)
        if runner is not None:
            print(f"PRISM unified view (synthetic session): http://127.0.0.1:{args.port}/unified",flush=True)
        server.serve_forever()


if __name__=="__main__":
    main()
