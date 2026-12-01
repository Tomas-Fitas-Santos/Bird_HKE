#!/usr/bin/env python3
"""Build a portable, read-only HTML viewer for a Bird_HKE video batch.

Usage: python Bird_HKE/tools/build_video_dashboard.py --batch /path/to/batch
Run again after more experiments finish to refresh the snapshot.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import os
import shutil
import subprocess
from urllib.parse import quote

import yaml


def relative_url(path: Path, batch: Path) -> str:
    return quote(Path(os.path.relpath(path, batch)).as_posix(), safe="/")


def available(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def video_preview(path: Path, browser_video: bool) -> Path:
    """Optionally make an H.264 playback copy; never overwrite source video."""
    if not browser_video or not available(path):
        return path
    target = path.with_name(path.stem + "_browser.mp4")
    if available(target) and target.stat().st_mtime >= path.stat().st_mtime:
        return target
    temporary = target.with_name(target.stem + ".tmp.mp4")
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
             "-i", str(path), "-an", "-vf", "scale=-2:min(720\\,ih)",
             "-c:v", "libx264", "-preset", "fast", "-crf", "23",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)],
            check=True,
        )
        temporary.replace(target)
        return target
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Preview conversion failed: {path}: {exc}")
        temporary.unlink(missing_ok=True)
        return path


def build_index(batch: Path, browser_video: bool = False) -> dict:
    run = json.loads((batch / "run_config.json").read_text(encoding="utf-8"))
    manifest_path = batch / "video_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else []
    sources = {str(item["alias"]): str(item["source"]) for item in manifest}
    summary = {}
    summary_path = batch / "run_results_summary.csv"
    if summary_path.is_file():
        with summary_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("config") and row.get("video"):
                    summary[(row["config"], row["video"])] = (
                        "failed" if "[FAILED]" in row.get("flags", "") else "completed"
                    )

    videos = []
    for entry in run["videos"]:
        path = Path(entry["video"])
        source = sources.get(str(path), str(path))
        marker = "/Bird_HKE/videos/"
        label = source.split(marker, 1)[-1] if marker in source else path.name
        videos.append({"id": path.stem, "label": label})

    records = []
    for config in run["configs"]:
        cfg_path = Path(config)
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        # Generated batch configs contain absolute, isolated output roots.
        output = Path(cfg.get("OUTPUT_DIR") or cfg["TEST"]["OUTPUT_DIR"]).resolve()
        relative = output.relative_to(batch / "results")
        if len(relative.parts) < 3:
            raise ValueError(f"Not a model/scenario/seed output: {output}")
        model, scenario, seed = "/".join(relative.parts[:-2]), relative.parts[-2], relative.parts[-1]
        for video in videos:
            folder = output / video["id"]
            status = summary.get((cfg_path.stem, video["id"]), "pending")
            record = {"model": model, "scenario": scenario, "seed": seed,
                      "video": video["id"], "status": status, "phases": {}}
            for phase in ("initial", "final"):
                directory = folder / phase
                path = directory / "head_pose_estimation.mp4"
                # Only preview a video from a completed run; a running writer
                # may not have finalized the MP4 container yet.
                playable = status == "completed" and available(path)
                preview = video_preview(path, browser_video) if playable else path
                metrics_path = directory / "evaluation_metrics.txt"
                plots = [{"label": p.stem, "url": relative_url(p, batch)}
                         for p in sorted(directory.glob("*.png")) if available(p)]
                record["phases"][phase] = {
                    "video": relative_url(preview, batch) if playable else None,
                    "original": relative_url(path, batch) if playable else None,
                    "metrics": metrics_path.read_text(encoding="utf-8", errors="replace")
                    if available(metrics_path) else "",
                    "plots": plots,
                }
            record["folder"] = relative_url(folder, batch) if folder.is_dir() else None
            records.append(record)
    reports = [{"label": name, "url": relative_url(batch / name, batch)}
               for name in ("run_results_summary.csv", "run_results_average.csv",
                            "hypothesis_OS_vs_CS.csv", "hypothesis_FD_HRNet.csv",
                            "video_manifest.json", "launcher.log")
               if available(batch / name)]
    return {"videos": videos, "records": records, "reports": reports, "batch": batch.name}


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bird_HKE | Video results</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f7fa;color:#192637;font:15px system-ui,sans-serif}
header,main{max-width:1600px;margin:auto;padding:24px}header{padding-bottom:8px}h1{font-size:26px;margin:0 0 8px}p{line-height:1.55}
.muted{color:#607081;font-size:13px}.controls{display:flex;flex-wrap:wrap;gap:14px;align-items:end;background:white;border:1px solid #dce2e9;border-radius:12px;padding:16px}
label{display:flex;flex-direction:column;gap:5px;font-weight:600}select,button{font:inherit;padding:9px;border:1px solid #c5ceda;border-radius:6px;background:white;color:inherit}button{cursor:pointer}
#grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,390px),1fr));gap:16px;margin-top:18px}
article{background:white;border:1px solid #dce2e9;border-radius:12px;padding:14px;min-width:0}h2{font-size:16px;margin:0 0 6px}
video,.empty{width:100%;aspect-ratio:16/9;background:#152231;border-radius:7px;object-fit:contain}
.empty{display:grid;place-items:center;color:#cdd5e0}a{color:#176391}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fa;padding:10px;font-size:12px}
.plots{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}.plots img{width:100%}details{margin-top:12px}summary{cursor:pointer;font-weight:600}
.report{display:inline-block;margin:4px 14px 4px 0}
</style></head>
<body><header><h1>Bird_HKE · Video results</h1><p id="subtitle" class="muted"></p><div id="reports"></div></header>
<main><div class="controls">
<label>Input video<select id="video"></select></label>
<label>Scenario<select id="scenario"><option>All</option><option>OS</option><option>CS</option><option>FD</option></select></label>
<label>Model<select id="model"><option>All</option></select></label>
<label>Predictions<select id="phase"><option value="initial">Raw / initial</option><option value="final">Filtered / final</option></select></label>
<label>Show<select id="status"><option>All</option><option>completed</option><option>pending</option><option>failed</option></select></label>
<button id="play">Play visible videos</button><button id="pause">Pause all</button>
</div><p class="muted">Results reflect the last dashboard generation. Without verified ground truth, motion and jitter are descriptive, not pose accuracy. Confidence scores may not be calibrated.</p>
<div id="grid"></div></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const d=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id);
function el(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n}
function option(parent,value,label){const n=el('option',label);n.value=value;parent.append(n)}
function link(label,url){const a=el('a',label);a.href=url;a.target='_blank';a.rel='noopener';return a}
for(const v of d.videos)option($('video'),v.id,v.label);
for(const m of [...new Set(d.records.map(r=>r.model))].sort())option($('model'),m,m);
const completed=d.records.filter(r=>r.status==='completed').length;
$('subtitle').textContent=d.batch+' · '+completed+' / '+d.records.length+' completed · '+d.videos.length+' input videos';
for(const r of d.reports){const a=link(r.label,r.url);a.className='report';$('reports').append(a)}
function render(){
  const grid=$('grid');grid.replaceChildren();
  const records=d.records.filter(r=>r.video===$('video').value&&
    ($('scenario').value==='All'||r.scenario===$('scenario').value)&&
    ($('model').value==='All'||r.model===$('model').value)&&
    ($('status').value==='All'||r.status===$('status').value));
  if(!records.length){grid.append(el('p','No matching results'));return}
  for(const r of records){
    const card=el('article');const phase=r.phases[$('phase').value];
    card.append(el('h2',r.model+' · '+r.scenario),el('p',r.seed+' · '+r.status,'muted'));
    if(phase.video){
      const v=el('video');v.src=phase.video;v.controls=true;v.preload='none';v.muted=true;
      card.append(v,link('Open original MP4',phase.original));
    }else{card.append(el('div',r.status==='completed'?'Video not available':r.status,'empty'))}
    if(phase.metrics){const detail=el('details');detail.append(el('summary','Metrics'),el('pre',phase.metrics));card.append(detail)}
    if(phase.plots.length){
      const detail=el('details');detail.append(el('summary','Plots ('+phase.plots.length+')'));
      const plots=el('div',undefined,'plots');
      for(const p of phase.plots){const a=link('',p.url),img=el('img');img.src=p.url;img.alt=p.label;img.loading='lazy';a.append(img,el('div',p.label,'muted'));plots.append(a)}
      detail.append(plots);card.append(detail);
    }
    grid.append(card);
  }
}
for(const id of ['video','scenario','model','phase','status'])$(id).addEventListener('change',render);
$('scenario').value='FD';
$('play').onclick=()=>document.querySelectorAll('video').forEach(v=>{v.currentTime=0;v.play().catch(()=>{})});
$('pause').onclick=()=>document.querySelectorAll('video').forEach(v=>v.pause());
render();
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--browser-video", action="store_true",
                        help="Create optional H.264 preview copies using ffmpeg (extra disk space/time).")
    args = parser.parse_args()
    batch = args.batch.resolve()
    if args.browser_video and not shutil.which("ffmpeg"):
        parser.error("--browser-video requires ffmpeg on PATH")
    payload = json.dumps(build_index(batch, args.browser_video), ensure_ascii=False).replace("<", "\\u003c")
    target = batch / "index.html"
    temporary = target.with_suffix(".html.tmp")
    temporary.write_text(HTML.replace("__DATA__", payload), encoding="utf-8")
    temporary.replace(target)
    print(f"Dashboard: {target}")


if __name__ == "__main__":
    main()
