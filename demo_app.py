"""Serve head-to-head generation and stream measured optimization steps."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
import torch
import uvicorn

from ideate import IdeationEngine
from train_phase_a_world import read_config


LOG = logging.getLogger("jepa.demo")
DEFAULT_CONFIG = Path("configs/eci_a100_gemma4_vjepa2.yaml")
PAGE = r"""<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>JEPA-JOBS 실시간 기획 비교</title>
<style>
:root{color-scheme:dark;--ink:#edf3ff;--muted:#a5b2cc;--accent:#63e5bc;--edge:#304055}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at top left,#20374c,#090e17 63%);color:var(--ink);font:16px/1.6 system-ui}
main{max-width:1300px;padding:54px 28px;margin:auto}h1{font-size:clamp(2.5rem,7vw,5rem);line-height:1;letter-spacing:-.07em;margin:0 0 16px}
label{display:block;margin:24px 0 8px;font-weight:650}textarea,input,button{font:inherit}textarea{width:100%;min-height:132px;background:#131d2c;color:var(--ink);border:1px solid var(--edge);padding:14px;border-radius:12px;resize:vertical}
button{background:var(--accent);color:#092018;border:0;border-radius:10px;padding:10px 18px;font-weight:700;cursor:pointer}button:disabled{opacity:.5;cursor:wait}
button:focus-visible,textarea:focus-visible{outline:2px solid #91adff;outline-offset:4px}
p,small{color:var(--muted)}.run{display:flex;gap:14px;align-items:center;margin:14px 0 20px}
.board{display:grid;grid-template-columns:1fr 1fr;gap:20px}.card,.plot{border:1px solid var(--edge);background:#101827;border-radius:14px;padding:18px;margin-top:16px}
h2{margin:2px 0 12px;font-size:1.15rem}.output{white-space:pre-wrap;overflow-wrap:anywhere}
canvas{display:block;width:100%;height:235px;margin-top:6px}@media(max-width:760px){.board{grid-template-columns:1fr}main{padding:30px 15px}}
</style>
<main><h1>JEPA-JOBS</h1><p>같은 요청으로 잠재 계획을 거친 기획안과 Gemma 4의 기본 응답을 비교합니다.</p>
<form><label for="prompt">기획 요청</label><textarea id="prompt" maxlength="8000" required></textarea>
<div class="run"><button type="submit">두 기획안 생성</button><small role="status" aria-live="polite" id="status"></small></div></form>
<section class="plot"><h2>실시간 잠재 계획 에너지</h2><canvas aria-label="최적화 스텝과 에너지"></canvas><small id="metrics"></small></section>
<div class="board"><section class="card"><h2>JEPA-JOBS</h2><div class="output" id="idea"></div></section>
<section class="card"><h2>Gemma 4 · Baseline</h2><div class="output" id="baseline"></div></section></div></main>
<script>
const $=(s)=>document.querySelector(s), trace=[];
function graph(){
 const c=$('canvas'), r=c.getBoundingClientRect(), w=r.width,h=r.height;
 c.width=Math.round(w*devicePixelRatio);c.height=Math.round(h*devicePixelRatio);
 const ctx=c.getContext('2d');ctx.scale(devicePixelRatio,devicePixelRatio);
 if(!trace.length)return;
 const ys=trace.map(p=>p.energy),min=Math.min.apply(null,ys),max=Math.max.apply(null,ys),range=Math.max(max-min,0.001);
 const left=55, right=12, top=12,bottom=28,y=(v)=>top+(max-v)*(h-top-bottom)/range;
 ctx.font='12px system-ui';ctx.fillStyle='#a5b2cc';ctx.strokeStyle='#304055';
 for(let k=0;k<5;k++){const v=max-k*range/4, yy=y(v);ctx.beginPath();ctx.moveTo(left,yy);ctx.lineTo(w-right,yy);ctx.stroke();ctx.fillText(v.toFixed(3),0,yy+4)}
 ctx.strokeStyle='#63e5bc';ctx.lineWidth=2;ctx.beginPath();
 trace.forEach((p,i)=>{const x=left+i*(w-left-right)/Math.max(trace.length-1,1);if(i===0)ctx.moveTo(x,y(p.energy));else ctx.lineTo(x,y(p.energy))});
 ctx.stroke();const last=trace[trace.length-1];ctx.fillText('스텝 '+last.step,w-right-42,h-4);
 $('#metrics').textContent='마찰 '+last.friction.toFixed(3)+' · 권능 '+last.empowerment.toFixed(3)+' · 압축 '+last.compression.toFixed(3);
}
function consume(line){
 if(!line.trim())return;
 const entry=JSON.parse(line);
 if(entry.kind==='step'){trace.push(entry.point);graph();$('#status').textContent='잠재 계획 스텝 '+entry.point.step;}
 if(entry.kind==='decoding')$('#status').textContent='두 기획안 생성 중';
 if(entry.kind==='complete'){$('#idea').textContent=entry.idea;$('#baseline').textContent=entry.baseline;
 $('#status').textContent='왕복 코사인 '+entry.cosine.toFixed(3);}
 if(entry.kind==='error')throw new Error(entry.message);
}
$('form').addEventListener('submit',async(event)=>{
 event.preventDefault();const prompt=$('#prompt').value.trim();if(!prompt)return;
 trace.length=0;graph();$('#metrics').textContent='';$('#idea').textContent='';$('#baseline').textContent='';
 $('button').disabled=true;$('#status').textContent='요청 접수';
 try{
   const response=await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt})});
   if(!response.ok)throw new Error((await response.json()).detail);
   const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='';
   for(;;){const part=await reader.read();if(part.done)break;buffer+=decoder.decode(part.value,{stream:true});
   const lines=buffer.split('\n');buffer=lines.pop();lines.forEach(consume);}
   consume(buffer+decoder.decode());
 }catch(error){$('#status').textContent=error.message;}
 finally{$('button').disabled=false;}
});
window.addEventListener('resize',graph);
</script></html>"""


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=8000)


def make_app(config, token_cap):
    @asynccontextmanager
    async def lifespan(app):
        cfg = read_config(config)
        checkpoints = Path(cfg["execution"]["checkpoints"])
        app.state.engine = IdeationEngine.load(
            cfg, torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            checkpoints / "phase_a_best.pt", checkpoints / "phase_b_best.pt", max_new_tokens=token_cap
        )
        app.state.seed = int(cfg["seed"])
        yield

    app = FastAPI(title="JEPA-JOBS", lifespan=lifespan)
    busy = threading.Lock()

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return PAGE

    @app.get("/health")
    async def health():
        return {"checkpoint_loaded": hasattr(app.state, "engine"), "busy": busy.locked()}

    @app.post("/api/run")
    async def run(body: GenerateRequest):
        prompt = body.prompt.strip()
        if not prompt:
            raise HTTPException(422, "기획 요청을 입력해 주세요.")
        if not busy.acquire(blocking=False):
            raise HTTPException(429, "다른 기획을 생성 중입니다. 완료 후 다시 요청해 주세요.")
        loop = asyncio.get_running_loop()
        events = asyncio.Queue()

        def emit(kind, **data):
            if not loop.is_closed():
                loop.call_soon_threadsafe(events.put_nowait, {"kind": kind, **data})

        def generate():
            try:
                engine = app.state.engine
                goal = int(engine.world.energy_config["steps"])

                def observe(point):
                    emit("step", point=point)
                    if point["step"] == goal:
                        emit("decoding")

                result = engine.run(prompt, app.state.seed, compare_baseline=True, on_step=observe)
                emit("complete", idea=result.text, baseline=result.baseline, cosine=result.cosine)
            except Exception:
                LOG.exception("Inference failed")
                emit("error", message="기획 생성이 중단됐습니다. 서버 로그에서 원인을 확인할 수 있습니다.")
            finally:
                busy.release()
                emit("end")

        async def stream():
            while True:
                event = await events.get()
                if event["kind"] == "end":
                    return
                yield json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n"

        try:
            loop.run_in_executor(None, generate)
        except RuntimeError:
            busy.release()
            raise
        return StreamingResponse(stream(), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--max-new-tokens", type=int, default=640)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    uvicorn.run(make_app(args.config, args.max_new_tokens), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
