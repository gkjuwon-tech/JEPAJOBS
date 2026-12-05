"""Generate a five-case blind showcase from actual training and inference artifacts."""
import argparse
import base64
import hashlib
import html
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from ideate import IdeationEngine
from train_phase_a_world import checkpoint_digest, read_config
from training_ops import atomic_json, utc_now


CASES = (
    ("게임", "인디 PC 게임 하나 기획해봐. 구현 가능하면서도 플레이어가 10시간 동안 손에서 못 놓을 핵심 메커니즘 중심으로."),
    ("뮤직비디오", "이별 후 찌질하게 슬픈 척하다가 45초 드롭에서 갑자기 개운하게 해방감 터지는 빠른 템포 신곡 뮤직비디오 콘티 짜줘."),
    ("사업", "20~30대 직장인이 매일 반복적으로 겪는 진짜 마찰을 없애고 돈 내고 쓸 만한 SaaS/앱 하나 기획해줘."),
    ("딥러닝 연구", "기존 생성 AI의 뻔한 확장이 아니라, 정보 압축이나 구조적 돌파구가 확실한 딥러닝 신규 연구 주제 하나 기획해줘."),
    ("영상 콘티", "조회수 100만 나올 만한 테크·심리 교양 유튜브 영상 기획과 도입~결말 콘티 짜줘."),
)
PALETTE = ("#62e6bf", "#a2abff", "#ffd17e", "#fa91bd", "#82ccff")
TERMS = ("energy", "friction", "empowerment", "compression")


def measured_results(engine, seed):
    cases = []
    for index, (domain, prompt) in enumerate(CASES):
        case_seed = seed + index
        print(f"Running measured case {index + 1}/{len(CASES)}: {domain}", flush=True)
        result = engine.run(prompt, case_seed, compare_baseline=True)
        if not result.text.strip() or not result.baseline or not result.baseline.strip():
            raise ValueError(f"{domain}: each measured comparison needs two nonempty responses")
        trace = result.plan.history
        if len(trace) < 2 or [row["step"] for row in trace] != list(range(len(trace))):
            raise ValueError(f"{domain}: incomplete planning trace")
        options = [("JEPA-JOBS", result.text), ("Gemma 4 E4B IT", result.baseline)]
        random.Random(case_seed).shuffle(options)
        options = dict(zip(("A", "B"), options, strict=True))
        cases.append({
            "domain": domain, "prompt": prompt, "seed": case_seed,
            "responses": {label: text for label, (_, text) in options.items()},
            "reveal": {label: source for label, (source, _) in options.items()},
            "history": trace, "round_trip_cosine": result.cosine,
        })
    return cases


def training_log(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) < 2 or not any(row["train_steps"] > 0 and row.get("best") for row in rows):
        raise ValueError(f"{path}: initial validation and a selected measured checkpoint are required")
    return rows


def style_axis(axis, title, x_label):
    axis.set_title(title, color="#e8edfb", loc="left", pad=11)
    axis.set_xlabel(x_label)
    axis.grid(alpha=0.16)
    for spine in axis.spines.values():
        spine.set_visible(False)


def produce_charts(root, phase_a, phase_b, cases):
    root.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "figure.facecolor": "#111829", "axes.facecolor": "#111829", "text.color": "#e8edfb",
        "axes.labelcolor": "#8d9db9", "xtick.color": "#8d9db9", "ytick.color": "#8d9db9",
        "legend.labelcolor": "#e8edfb", "font.size": 10,
    }):
        world, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
        for axis, metric, title in zip(axes, ("prediction_loss", "friction_mse"),
                                       ("Validation state prediction loss", "Validation friction MSE"), strict=True):
            for color, domain in zip(PALETTE, phase_a[0]["domains"], strict=True):
                points = [(row["epoch"], row["domains"].get(domain, {}).get(metric)) for row in phase_a]
                points = [(step, value) for step, value in points if value is not None]
                if points:
                    axis.plot(*zip(*points), color=color, label=domain, marker="o", linewidth=2)
            style_axis(axis, title, "Epoch · 0 is pretraining baseline")
        axes[0].legend(frameon=False, fontsize=8)
        world.savefig(root / "phase_a_convergence.png", dpi=165)
        plt.close(world)

        translator, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
        epochs = [row["epoch"] for row in phase_b]
        axes[0].plot(epochs, [row["validation/cosine"] for row in phase_b], color=PALETTE[0], marker="o", label="Sampled")
        axes[0].plot(epochs, [row["validation/baseline_cosine"] for row in phase_b], color=PALETTE[1],
                     marker="s", label="Greedy SCST reference")
        axes[0].legend(frameon=False)
        axes[1].plot(epochs, [row["validation/kl"] for row in phase_b], color=PALETTE[2], marker="o")
        style_axis(axes[0], "Hard-text round-trip cosine", "Epoch")
        style_axis(axes[1], "KL on sampled token support", "Epoch")
        translator.savefig(root / "phase_b_roundtrip.png", dpi=165)
        plt.close(translator)

        energy, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
        case_names = ("Game", "Music video", "Business", "Research", "Storyboard")
        for axis, name in zip(axes.flat, TERMS, strict=True):
            for color, label, entry in zip(PALETTE, case_names, cases, strict=True):
                axis.plot([step["step"] for step in entry["history"]], [step[name] for step in entry["history"]],
                          color=color, linewidth=2, label=label)
            style_axis(axis, name.title(), "Latent optimization step")
        axes[0, 0].legend(frameon=False, fontsize=8)
        energy.savefig(root / "energy_ball_trajectories.png", dpi=165)
        plt.close(energy)


def image_data(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def render_html(output, cases, charts, provenance):
    embedded = json.dumps(cases, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    captions = ("월드모델 검증 손실과 마찰 추정 오차", "잠재 왕복 코사인과 KL", "다섯 사례의 잠재 에너지와 구성 항")
    figures = "".join(f'<figure><img src="{image_data(image)}" alt="{label}"><figcaption>{label}</figcaption></figure>'
                      for image, label in zip(charts, captions, strict=True))
    document = """<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>JEPA-JOBS · 기획 블라인드 비교</title>
<style>
:root{color-scheme:dark;--ground:#0a0e18;--panel:#111829;--line:#293653;--text:#eff4ff;--muted:#a5b2cd;--accent:#62e6bf}
*{box-sizing:border-box}body{margin:0;color:var(--text);background:radial-gradient(ellipse at top left,#18273f 0%,transparent 55%),var(--ground);font:16px/1.65 system-ui,sans-serif}
main{max-width:1280px;padding:52px 30px 72px;margin:auto}header{border-bottom:1px solid var(--line);padding-bottom:30px;margin-bottom:34px}
h1{font-size:clamp(2.5rem,7vw,5rem);line-height:1;letter-spacing:-.07em;margin:14px 0 24px}h2,h3{line-height:1.3}
p,summary,figcaption{color:var(--muted)}.architecture,.badges,.tabs{display:flex;gap:.65rem;flex-wrap:wrap}.architecture span,.badges span,.tabs button,button{background:#172133;color:var(--text);border:1px solid var(--line);padding:.48rem .85rem;border-radius:.65rem}
button{font:inherit;cursor:pointer}.tabs button[aria-selected=true],#reveal:hover{border-color:var(--accent);color:var(--accent)}button:focus-visible{outline:2px solid var(--accent);outline-offset:4px}
.results{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:18px 0}article,figure,.analysis{background:var(--panel);border:1px solid var(--line);border-radius:1rem;padding:19px;margin:0}
article h3{margin:0 0 14px}article div{white-space:pre-wrap;overflow-wrap:anywhere}.analysis canvas{display:block;width:100%;height:238px;margin-top:10px}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:16px}.charts figure:last-child{grid-column:1/-1}img{max-width:100%;display:block}figcaption{margin-top:10px}details{margin:32px 0}summary{cursor:pointer}
@media(max-width:760px){main{padding:32px 15px}.charts,.results{grid-template-columns:1fr}}
</style>
<main><header><h1>JEPA-JOBS</h1><p>하나의 프롬프트에서 나온 두 응답을 모델 이름 없이 먼저 비교합니다.</p>
<div class="architecture"><span>Gemma 4 문맥 인코딩</span><span>V-JEPA 2 잠재 계획</span><span>Soft Prompt 번역</span><span>텍스트 왕복 측정</span></div></header>
<section><h2>블라인드 A/B</h2><div class="tabs" role="tablist" aria-label="기획 분야"></div><p id="prompt"></p>
<div class="results"><article><h3 id="a-title">A</h3><div id="a"></div></article><article><h3 id="b-title">B</h3><div id="b"></div></article></div>
<button id="reveal" type="button">모델 이름 공개</button>
<details><summary>JEPA-JOBS 에너지와 왕복 지표 보기</summary><div class="analysis"><div class="badges"></div>
<canvas aria-label="스텝별 계획 에너지 그래프"></canvas></div></details></section>
<section><h2>학습 및 추론 측정</h2><div class="charts">%%FIGURES%%</div><details><summary>체크포인트와 측정 근거</summary><pre>%%PROVENANCE%%</pre></details></section>
</main><script type="application/json" id="measurements">%%DATA%%</script><script>
const cases=JSON.parse(document.querySelector('#measurements').textContent);
const tabs=document.querySelector('.tabs'), select=(s)=>document.querySelector(s);
let current=0, revealed=false;
function graph(series){
  const c=select('canvas'), rect=c.getBoundingClientRect();
  if(!rect.width) return;
  c.width=Math.round(rect.width*devicePixelRatio);c.height=Math.round(rect.height*devicePixelRatio);
  const x=c.getContext('2d'); x.scale(devicePixelRatio,devicePixelRatio);
  const w=rect.width,h=rect.height, l=58,r=16,t=18,b=36, ys=series.map(row=>row.energy);
  const min=Math.min.apply(null,ys),max=Math.max.apply(null,ys),span=Math.max(max-min,1e-8);
  const y=(v)=>t+(max-v)*(h-t-b)/span;
  x.font='12px system-ui';x.fillStyle='#a5b2cd';x.strokeStyle='#293653';
  for(let k=0;k<5;k++){const v=max-span*k/4, yy=y(v);x.beginPath();x.moveTo(l,yy);x.lineTo(w-r,yy);x.stroke();x.fillText(v.toFixed(3),0,yy+4)}
  x.fillText('0',l,h-9);x.fillText(String(series.length-1),w-r-16,h-9);x.fillText('계획 스텝',w/2-27,h-9);
  x.beginPath();x.lineWidth=2.5;x.strokeStyle='#62e6bf';
  series.forEach((row,i)=>{const xx=l+i*(w-l-r)/(series.length-1);if(i===0)x.moveTo(xx,y(row.energy));else x.lineTo(xx,y(row.energy))});x.stroke();
}
function paint(){
  const item=cases[current];select('#prompt').textContent=item.prompt;
  for(const key of ['A','B']){select('#'+key.toLowerCase()).textContent=item.responses[key];select('#'+key.toLowerCase()+'-title').textContent=revealed?key+' · '+item.reveal[key]:key;}
  select('#reveal').textContent=revealed?'모델 이름 숨기기':'모델 이름 공개';
  Array.from(tabs.children).forEach((button,i)=>button.setAttribute('aria-selected',String(i===current)));
  const first=item.history[0],last=item.history[item.history.length-1],metrics=select('.badges');metrics.replaceChildren();
  for(const [name,k] of [['에너지','energy'],['마찰','friction'],['권능','empowerment'],['압축','compression']]){
    const badge=document.createElement('span');badge.textContent=name+' '+first[k].toFixed(3)+' → '+last[k].toFixed(3);metrics.append(badge);
  }
  const similarity=document.createElement('span');similarity.textContent='왕복 코사인 '+item.round_trip_cosine.toFixed(3);metrics.append(similarity);
  graph(item.history);
}
cases.forEach((item,i)=>{const b=document.createElement('button');b.type='button';b.role='tab';b.textContent=item.domain;b.onclick=()=>{current=i;revealed=false;paint()};tabs.append(b)});
select('#reveal').onclick=()=>{revealed=!revealed;paint()};
select('details').addEventListener('toggle',()=>graph(cases[current].history));
window.addEventListener('resize',()=>graph(cases[current].history));paint();
</script></html>"""
    document = document.replace("%%FIGURES%%", figures).replace("%%PROVENANCE%%", html.escape(json.dumps(provenance, indent=2, ensure_ascii=False)))
    output.write_text(document.replace("%%DATA%%", embedded), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("showcase"))
    parser.add_argument("--max-new-tokens", type=int, default=640)
    args = parser.parse_args()
    cfg = read_config(args.config)
    logs = Path(cfg["execution"]["logs"])
    checkpoints = Path(cfg["execution"]["checkpoints"])
    paths = [checkpoints / f"phase_{phase}_best.pt" for phase in ("a", "b")]
    phase_a, phase_b = (training_log(logs / f"phase_{phase}_metrics.jsonl") for phase in ("a", "b"))
    selection = [json.loads(path.with_suffix(".json").read_text(encoding="utf-8")) for path in paths]
    if any(checkpoint_digest(path) != row["sha256"] for path, row in zip(paths, selection, strict=True)):
        raise ValueError("A selected best checkpoint failed its SHA-256 verification")
    if not torch.cuda.is_available():
        raise RuntimeError("This showcase must be generated from the actual run on CUDA")
    engine = IdeationEngine.load(cfg, torch.device("cuda"), *paths, max_new_tokens=args.max_new_tokens)
    cases = measured_results(engine, cfg["seed"])
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = {"timestamp_utc": utc_now(), "gpu": torch.cuda.get_device_name(), "token_cap": args.max_new_tokens,
                  "models": {"llm": cfg["llm"]["model_id"], "world": cfg["world"]["model_id"]},
                  "checkpoints": {phase: row for phase, row in zip(("a", "b"), selection, strict=True)},
                  "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest()}
    atomic_json(args.output / "ab_results.json", {"provenance": provenance, "cases": cases})
    chart_root = args.output / "charts"
    produce_charts(chart_root, phase_a, phase_b, cases)
    images = [chart_root / f"{name}.png" for name in (
        "phase_a_convergence", "phase_b_roundtrip", "energy_ball_trajectories")]
    render_html(args.output / "jepa_jobs_showcase.html", cases, images, provenance)


if __name__ == "__main__":
    main()
