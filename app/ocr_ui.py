"""
Browser UI for the Mongolian OCR pipeline (Windows or Linux).

Start (in WSL, kraken-env active, inside the folder with ocr_book.py etc.):
    pip install flask pymupdf
    python ocr_ui.py --models ~/mongol/test --font monbaiti.ttf --lexicon lexicon.json
Then open  http://localhost:8000  in the Windows browser.

Select one or more PDFs / page images -> they are queued and processed one by one
with ocr_book.py. Each job gets: recognised text (.txt), rebuilt PDF, and a vertical
preview of the text in the browser.
"""
import argparse, html, json, os, re, shutil, subprocess, sys, threading, time, uuid
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file

from cut_columns import imread_u, imwrite_u

HERE = Path(__file__).resolve().parent
app = Flask(__name__)
CFG = {}
JOBS = {}            # id -> dict
QUEUE = []           # job ids waiting
LOCK = threading.Lock()


# ----------------------------------------------------------------------------- jobs on disk
def save_meta(job):
    try:
        (Path(job["dir"]) / "job.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def load_jobs():
    """Jobs survive a restart of the UI."""
    for f in Path(CFG["jobs"]).glob("*/job.json"):
        try:
            j = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if j.get("status") in ("queued", "running"):
            j["status"] = "error"
            j["log"] = j.get("log", []) + ["interrupted (UI was closed)"]
        JOBS[j["id"]] = j


# ----------------------------------------------------------------------------- worker
def count_pages(path):
    if path.suffix.lower() != ".pdf":
        return 1
    try:
        import fitz
        return len(fitz.open(path))
    except Exception:
        return 0


def run_job(job):
    out = Path(job["dir"]) / "out"
    cmd = [sys.executable, "-u", str(HERE / "ocr_book.py"), job["file"],
           "--model", job["model"], "--font", CFG["font"], "--out", str(out),
           "--device", job["device"], "--pdf-font", font_path(job.get("outfont"))]
    if job["correct"] and CFG.get("lexicon"):
        cmd += ["--lexicon", CFG["lexicon"]]
    if not job["pdf"]:
        cmd += ["--no-pdf"]
    job["status"] = "running"
    job["started"] = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=HERE)
    for line in p.stdout:
        line = line.rstrip()
        if "FutureWarning" in line or "warnings.warn" in line:
            continue
        job["log"].append(line)
        job["log"] = job["log"][-200:]
        m = re.match(r"page (\d+):", line)
        if m:
            job["done_pages"] = int(m.group(1))
    p.wait()
    job["finished"] = time.time()
    stem = Path(job["file"]).stem
    txt, pdf = out / f"{stem}.txt", out / f"{stem}_rebuilt.pdf"
    job["txt"] = str(txt) if txt.exists() else None
    job["pdfout"] = str(pdf) if pdf.exists() else None
    job["status"] = "done" if p.returncode == 0 and job["txt"] else "error"
    save_meta(job)


def worker():
    while True:
        jid = None
        with LOCK:
            if QUEUE:
                jid = QUEUE.pop(0)
        if jid is None:
            time.sleep(0.5)
            continue
        try:
            run_job(JOBS[jid])
        except Exception as e:  # keep the worker alive
            JOBS[jid]["status"] = "error"
            JOBS[jid]["log"].append(f"internal error: {e}")


# ----------------------------------------------------------------------------- API
def models():
    d = Path(CFG["models"]).expanduser()
    return sorted([p.name for p in d.glob("*.onnx")] + [p.name for p in d.glob("*.safetensors")]
                  + [p.name for p in d.glob("*.mlmodel")], reverse=True)


def font_name(p):
    """Family name from the font's name table (falls back to the file name)."""
    import struct
    try:
        b = Path(p).read_bytes()
        n = struct.unpack(">H", b[4:6])[0]
        for i in range(n):
            tag, _, off, ln = struct.unpack(">4sIII", b[12 + 16 * i: 28 + 16 * i])
            if tag == b"name":
                cnt, so = struct.unpack(">HH", b[off + 2: off + 6])
                best = {}
                for k in range(cnt):
                    pid, eid, lid, nid, l, o = struct.unpack(">6H", b[off + 6 + 12 * k: off + 18 + 12 * k])
                    raw = b[off + so + o: off + so + o + l]
                    if nid in (1, 4) and pid == 3 and lid in (0x409, 0x804, 0x404):
                        best.setdefault((nid, lid != 0x409), raw.decode("utf-16-be", "ignore"))
                    elif nid in (1, 4) and pid == 1:
                        best.setdefault((nid, 2), raw.decode("latin-1", "ignore"))
                for key in sorted(best, key=lambda k: (k[1], -k[0])):
                    if best[key].strip():
                        return best[key].strip()
    except Exception:
        pass
    return Path(p).stem.replace("_", " ")


_FONTS = {}


def fonts():
    """Output fonts: Mongolian Baiti (default) + every .ttf/.otf in the fonts folder."""
    d = Path(CFG["fonts"])
    key = tuple(sorted((str(p), p.stat().st_mtime) for p in d.rglob("*"))) if d.is_dir() else ()
    if _FONTS.get("key") == key:
        return _FONTS["list"]
    out = {"Mongolian Baiti": CFG["font"]}
    if d.is_dir():
        for p in sorted(d.rglob("*"), key=lambda p: p.name.lower()):
            if p.suffix.lower() in (".ttf", ".otf") and p.stem.lower() != "monbaiti":
                out.setdefault(font_name(p), str(p))
    out = {"Mongolian Baiti": out.pop("Mongolian Baiti")} | dict(sorted(out.items(), key=lambda kv: kv[0].lower()))
    _FONTS.update(key=key, list=out)
    return out


def font_path(name):
    return fonts().get(name or "", CFG["font"])


@app.get("/")
def index():
    return PAGE.replace("__MODELS__", json.dumps(models())).replace("__FONTS__", json.dumps(list(fonts())))


@app.get("/font.ttf")
def font():
    return send_file(CFG["font"], mimetype="font/ttf")


@app.get("/font/<path:name>")
def font_named(name):
    p = font_path(name)
    return send_file(p, mimetype="font/otf" if p.lower().endswith(".otf") else "font/ttf", max_age=86400)


@app.post("/upload")
def upload():
    files = request.files.getlist("files")
    model = request.form.get("model") or (models() or [""])[0]
    if not model:
        return jsonify(error="no model found in models folder"), 400
    ids = []
    for f in files:
        if not f.filename:
            continue
        jid = uuid.uuid4().hex[:8]
        d = Path(CFG["jobs"]) / jid
        d.mkdir(parents=True, exist_ok=True)
        name = Path(f.filename).name
        path = d / name
        f.save(path)
        JOBS[jid] = dict(id=jid, name=name, file=str(path), dir=str(d), status="queued",
                         model=str(Path(CFG["models"]).expanduser() / model),
                         device=request.form.get("device", "cuda:0"),
                         correct=request.form.get("correct") == "1",
                         pdf=request.form.get("pdf") == "1",
                         outfont=request.form.get("font") or "Mongolian Baiti",
                         pages=count_pages(path), done_pages=0, log=[], created=time.time())
        save_meta(JOBS[jid])
        with LOCK:
            QUEUE.append(jid)
        ids.append(jid)
    return jsonify(ids=ids)


@app.get("/jobs")
def jobs():
    out = []
    for j in sorted(JOBS.values(), key=lambda j: -j["created"]):
        out.append({k: j.get(k) for k in ("id", "name", "status", "pages", "done_pages", "started", "finished")}
                   | {"model": Path(j["model"]).name, "font": j.get("outfont", "Mongolian Baiti"), "has_pdf": bool(j.get("pdfout")),
                      "has_txt": bool(j.get("txt")), "log": j["log"][-6:]})
    return jsonify(out)


@app.get("/job/<jid>/<kind>")
def job_file(jid, kind):
    j = JOBS.get(jid) or abort(404)
    stem = Path(j["name"]).stem
    if kind == "txt" and j.get("txt"):
        return send_file(j["txt"], as_attachment=True, download_name=f"{stem}.txt")
    if kind == "pdf" and j.get("pdfout"):
        return send_file(j["pdfout"], as_attachment=request.args.get("dl") == "1",
                         download_name=f"{stem}_rebuilt.pdf")
    if kind == "original":
        return send_file(j["file"])
    if kind == "text" and j.get("txt"):
        return Path(j["txt"]).read_text(encoding="utf-8"), 200, {"Content-Type": "text/plain; charset=utf-8"}
    abort(404)


@app.post("/clear")
def clear():
    """Remove all finished / failed jobs (and their files). Running and queued jobs stay."""
    n = 0
    for jid, j in list(JOBS.items()):
        if j["status"] in ("done", "error"):
            shutil.rmtree(j["dir"], ignore_errors=True)
            del JOBS[jid]
            n += 1
    return jsonify(removed=n)


@app.post("/job/<jid>/delete")
def delete_job(jid):
    j = JOBS.get(jid) or abort(404)
    with LOCK:
        if jid in QUEUE:
            QUEUE.remove(jid)
    if j["status"] == "running":
        return jsonify(error="job is running"), 409
    shutil.rmtree(j["dir"], ignore_errors=True)
    del JOBS[jid]
    return jsonify(ok=True)


def layouts(j):
    work = Path(j["dir"]) / "out" / "work"
    return sorted(work.glob("*_layout.json"))


@app.get("/job/<jid>/pages")
def job_pages(jid):
    """Per page: size and the recognised columns with their boxes (for the side-by-side view)."""
    j = JOBS.get(jid) or abort(404)
    out = []
    for k, lp in enumerate(layouts(j)):
        lay = json.loads(lp.read_text(encoding="utf-8"))
        out.append({"n": k, "w": lay["width"], "h": lay["height"],
                    "cols": [{"b": c["box"], "t": c["text"]} for c in lay["columns"]]})
    return jsonify(out)


@app.get("/job/<jid>/page/<int:n>.jpg")
def job_page_img(jid, n):
    """The scanned page, scaled down to a light JPEG for the browser (cached)."""
    j = JOBS.get(jid) or abort(404)
    ls = layouts(j)
    if not 0 <= n < len(ls):
        abort(404)
    view = ls[n].with_name(ls[n].stem.replace("_layout", "") + "_view.jpg")
    if not view.exists():
        import cv2
        lay = json.loads(ls[n].read_text(encoding="utf-8"))
        img = imread_u(lay["image"])
        if img is None:
            abort(404)
        s = min(1.0, 1600 / max(img.shape[:2]))
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        imwrite_u(view, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return send_file(view, mimetype="image/jpeg", max_age=3600)


# ----------------------------------------------------------------------------- page
PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Mongolian OCR</title>
<style>
@font-face { font-family: mb; src: url("/font.ttf"); }
:root { --bg:#f6f5f2; --card:#fff; --ink:#1d1d1f; --muted:#6b6b70; --line:#e4e2dc; --acc:#2f5d8a; --hl:#e8a33d; }
* { box-sizing: border-box; }
body { margin:0; font:15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; background:var(--bg); color:var(--ink); }
header { padding:22px 32px 6px; }
h1 { margin:0; font-size:22px; font-weight:650; letter-spacing:-.01em; }
header p { margin:4px 0 0; color:var(--muted); }
main { display:grid; grid-template-columns: 360px 1fr; gap:24px; padding:18px 32px 24px; align-items:start; }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px; }
.drop { border:2px dashed var(--line); border-radius:10px; padding:26px 14px; text-align:center; color:var(--muted); cursor:pointer; }
.drop.hover { border-color:var(--acc); background:#eef3f8; }
.drop b { color:var(--ink); }
label { display:block; font-size:13px; color:var(--muted); margin:14px 0 4px; }
select { width:100%; padding:7px 8px; border:1px solid var(--line); border-radius:8px; font:inherit; background:#fff; }
.row { display:flex; gap:16px; margin-top:12px; }
.row label { display:flex; align-items:center; gap:6px; margin:0; color:var(--ink); font-size:14px; }
button { font:600 14px system-ui; cursor:pointer; border-radius:8px; }
.primary { margin-top:16px; width:100%; padding:10px; border:0; background:var(--acc); color:#fff; font-size:15px; }
.primary:disabled { opacity:.45; cursor:default; }
.ghost { padding:5px 12px; border:1px solid var(--line); background:#fff; color:var(--ink); }
.ghost:hover { border-color:var(--acc); color:var(--acc); }
#chosen { margin-top:10px; font-size:13px; color:var(--muted); }
.jtop { display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; }
.jtop b { font-size:15px; }
.job { border-top:1px solid var(--line); padding:12px 0; }
.job.sel { background:linear-gradient(90deg,#eef3f8,transparent); }
.jh { display:flex; justify-content:space-between; gap:10px; align-items:baseline; }
.jn { font-weight:600; word-break:break-all; }
.jr { display:flex; gap:8px; align-items:center; }
.st { font-size:12px; padding:2px 8px; border-radius:99px; background:#eee; white-space:nowrap; }
.st.running { background:#e3edf7; color:var(--acc); } .st.done { background:#e5f2e7; color:#2d6a3a; } .st.error { background:#f8e4e2; color:#9a2f24; }
.x { border:0; background:none; color:var(--muted); font-size:18px; line-height:1; padding:0 4px; }
.x:hover { color:#9a2f24; }
.bar { height:6px; background:#eee; border-radius:9px; margin:8px 0 6px; overflow:hidden; }
.bar i { display:block; height:100%; background:var(--acc); width:0; transition:width .4s; }
.meta { font-size:12px; color:var(--muted); }
.links a { margin-right:14px; font-size:14px; color:var(--acc); text-decoration:none; cursor:pointer; }
.links a.main { font-weight:600; }
.log { font:12px ui-monospace, Consolas, monospace; color:var(--muted); white-space:pre-wrap; margin-top:6px; max-height:5.5em; overflow:hidden; }
.empty { color:var(--muted); font-size:14px; }

/* side-by-side viewer */
#viewer { display:none; margin:0 32px 40px; }
.vh { display:flex; justify-content:space-between; align-items:center; gap:16px; flex-wrap:wrap; margin-bottom:14px; }
.vh b { font-size:16px; }
.vtools { display:flex; gap:10px; align-items:center; font-size:13px; color:var(--muted); }
.vtools input[type=range] { width:140px; }
.heads { display:grid; grid-template-columns:1fr 1fr; gap:18px; font-size:12px; color:var(--muted);
         text-transform:uppercase; letter-spacing:.06em; margin-bottom:6px; position:sticky; top:0; background:var(--card); padding:6px 0; z-index:3; }
.pair { display:grid; grid-template-columns:1fr 1fr; gap:18px; margin-bottom:22px; }
.pg { position:relative; border:1px solid var(--line); border-radius:6px; overflow:hidden; background:#fff; }
.pg img { display:block; width:100%; height:auto; }
.pg .hlbox { position:absolute; border:2px solid var(--hl); background:rgba(232,163,61,.15); pointer-events:none; display:none; }
.ocr { background:#fffefb; }
.ocr .col { position:absolute; cursor:text; border-radius:2px; display:flex; justify-content:center; }
.ocr .col .in { font-family:var(--mf, mb), mb, serif; writing-mode:vertical-lr; white-space:nowrap; line-height:1.15; color:#111;
            display:flex; align-items:center; height:100%; flex:none; transform-origin:top center; }
.ocr .col .in > span { flex:none; }
/* dot leader: stretches to fill the column, like in the printed table of contents */
.ocr .col .in > i.lead { flex:1 1 auto; min-height:1.2em; align-self:stretch; margin:0 .15em;
            background-image:radial-gradient(circle, #222 0.07em, transparent 0.09em);
            background-size:100% .42em; background-repeat:repeat-y; background-position:center top; }
.ocr .col:hover, .ocr .col.on { background:rgba(232,163,61,.18); }
.ocr .pno { position:absolute; right:8px; bottom:6px; font-size:11px; color:var(--muted); writing-mode:horizontal-tb; font-family:system-ui; }
.pno-l { font-size:12px; color:var(--muted); margin:-16px 0 8px; }
</style></head><body>
<header><h1>Mongolian OCR</h1><p>Scanned books in traditional Mongolian &rarr; text. Runs locally on this PC.</p></header>
<main>
  <section class="card">
    <div class="drop" id="drop"><b>Choose PDFs or page images</b><br>or drop them here
      <input type="file" id="file" multiple accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff" hidden></div>
    <div id="chosen"></div>
    <label>Model</label><select id="model"></select>
    <div id="devrow"><label>Run on</label>
    <select id="device"><option value="cuda:0">GPU (fast)</option><option value="cpu">CPU (use while training runs)</option></select></div>
    <label>Output font <span style="font-size:12px">(viewer and rebuilt PDF; recognition is the same)</span></label><select id="font"></select>
    <div class="row"><label><input type="checkbox" id="correct" checked> Spelling correction</label>
      <label><input type="checkbox" id="pdf"> Rebuilt PDF file</label></div>
    <button class="primary" id="go" disabled>Start OCR</button>
  </section>
  <section class="card">
    <div class="jtop"><b>Jobs</b><button class="ghost" id="clear" title="Remove all finished and failed jobs and their files">Clear finished</button></div>
    <div id="jobs"><div class="empty">No jobs yet.</div></div>
  </section>
</main>
<section class="card" id="viewer">
  <div class="vh"><b id="vt"></b>
    <div class="vtools">
      <label style="margin:0">Font <select id="vfont" style="width:auto;padding:3px 6px"></select></label>
      <label style="margin:0">Size <input type="range" id="zoom" min="40" max="100" value="100"></label>
      <button class="ghost" id="copyall">Copy all text</button>
      <span id="dltxt"></span>
      <button class="ghost" onclick="closeV()">Close</button>
    </div>
  </div>
  <div id="vbody"></div>
</section>
<script>
const MODELS = __MODELS__, FONTS = __FONTS__;
const $ = s => document.querySelector(s);
const sel = $('#model');
MODELS.forEach(m => sel.add(new Option(m, m)));
// ONNX models run on the CPU (onnxruntime); the GPU/CPU choice is only for Kraken models
const devRow = () => { document.querySelector('#devrow').style.display = sel.value.endsWith('.onnx') ? 'none' : ''; };
sel.addEventListener('change', devRow);
if (!MODELS.length) sel.add(new Option('no model found', ''));
devRow();
// output font: chosen at upload (also used for the rebuilt PDF), changeable in the viewer
const fsel = $('#font'), vfs = $('#vfont');
FONTS.forEach(f => { fsel.add(new Option(f, f)); vfs.add(new Option(f, f)); });
try { const f = localStorage.getItem('ocrFont'); if (FONTS.includes(f)) fsel.value = f; } catch (e) {}
fsel.onchange = () => { try { localStorage.setItem('ocrFont', fsel.value); } catch (e) {} };
const LOADED = {};
async function useFont(name) {
  vfs.value = name;
  if (name === 'Mongolian Baiti' || !FONTS.includes(name)) { document.body.style.removeProperty('--mf'); fitAll(); return; }
  const fam = 'f' + FONTS.indexOf(name);
  if (!LOADED[fam]) {
    try { const ff = new FontFace(fam, `url("/font/${encodeURIComponent(name)}")`); await ff.load(); document.fonts.add(ff); LOADED[fam] = 1; }
    catch (e) { console.log('font failed', name, e); return; }
  }
  document.body.style.setProperty('--mf', fam); fitAll();
}
vfs.onchange = () => useFont(vfs.value);
let picked = [], current = null, PAGES = [], VFONT = {};
const drop = $('#drop'), input = $('#file');
drop.onclick = () => input.click();
input.onchange = () => setFiles([...input.files]);
['dragover','dragenter'].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.add('hover'); }));
['dragleave','drop'].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.remove('hover'); }));
drop.addEventListener('drop', ev => setFiles([...ev.dataTransfer.files]));
function setFiles(f) { picked = f; $('#chosen').textContent = f.length ? f.map(x => x.name).join(', ') : ''; $('#go').disabled = !f.length || !MODELS.length; }
$('#go').onclick = async () => {
  const fd = new FormData();
  picked.forEach(f => fd.append('files', f));
  fd.append('model', sel.value); fd.append('device', $('#device').value);
  fd.append('font', fsel.value);
  fd.append('correct', $('#correct').checked ? '1' : '0'); fd.append('pdf', $('#pdf').checked ? '1' : '0');
  $('#go').disabled = true; $('#go').textContent = 'Uploading…';
  await fetch('/upload', { method: 'POST', body: fd });
  $('#go').textContent = 'Start OCR'; setFiles([]); input.value = ''; poll();
};
$('#clear').onclick = async () => {
  if (!confirm('Remove all finished and failed jobs and their files?')) return;
  await fetch('/clear', { method: 'POST' });
  if (current) closeV();
  poll();
};
async function del(id) {
  if (!confirm('Remove this job and its files?')) return;
  await fetch(`/job/${id}/delete`, { method: 'POST' });
  if (current === id) closeV();
  poll();
}
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function dur(j) { if (!j.started) return ''; const s = Math.round((j.finished || Date.now()/1000) - j.started); return s < 60 ? s + ' s' : Math.floor(s/60) + ' min ' + (s%60) + ' s'; }
async function poll() {
  const jobs = await (await fetch('/jobs')).json();
  jobs.forEach(j => { VFONT[j.id] = j.font; });
  if (!jobs.length) { $('#jobs').innerHTML = '<div class="empty">No jobs yet.</div>'; return; }
  $('#jobs').innerHTML = jobs.map(j => {
    const pct = j.status === 'done' ? 100 : (j.pages ? Math.round(100 * j.done_pages / j.pages) : 0);
    const links = j.status === 'done' ? `<div class="links">
        <a class="main" onclick="view('${j.id}','${esc(j.name)}')">compare side by side</a>
        <a href="/job/${j.id}/txt">download .txt</a>
        ${j.has_pdf ? `<a href="/job/${j.id}/pdf?dl=1">download PDF</a>` : ''}
        <a href="/job/${j.id}/original" target="_blank">original file</a></div>` : '';
    const x = j.status !== 'running' ? `<button class="x" title="Remove" onclick="del('${j.id}')">&times;</button>` : '';
    return `<div class="job ${current === j.id ? 'sel' : ''}"><div class="jh"><span class="jn">${esc(j.name)}</span>
      <span class="jr"><span class="st ${j.status}">${j.status}</span>${x}</span></div>
      <div class="bar"><i style="width:${pct}%"></i></div>
      <div class="meta">${j.done_pages}/${j.pages || '?'} pages · ${esc(j.model)} · ${esc(j.font || 'Mongolian Baiti')} ${dur(j) ? '· ' + dur(j) : ''}</div>
      ${links}${j.status !== 'done' && j.log.length ? `<div class="log">${esc(j.log.join('\n'))}</div>` : ''}</div>`;
  }).join('');
}

/* ---------- side-by-side viewer: scanned page | recognised text at the same place ---------- */
async function view(id, name) {
  current = id;
  PAGES = await (await fetch(`/job/${id}/pages`)).json();
  $('#vt').textContent = name;
  $('#dltxt').innerHTML = `<a href="/job/${id}/txt" class="links">download .txt</a>`;
  $('#vbody').innerHTML = `<div class="heads"><span>Original scan</span><span>OCR text (hover a column to find it in the scan)</span></div>` +
    PAGES.map(p => `
    <div class="pair" data-n="${p.n}">
      <div class="pg" style="aspect-ratio:${p.w}/${p.h}"><img loading="lazy" src="/job/${id}/page/${p.n}.jpg"><div class="hlbox"></div></div>
      <div class="pg ocr" style="aspect-ratio:${p.w}/${p.h}">
        ${p.cols.map((c, i) => `<div class="col" data-i="${i}" title="column ${i + 1}" style="${box(c.b, p)}"><div class="in">${colHtml(c.t)}</div></div>`).join('')}
        <span class="pno">page ${p.n + 1}</span>
      </div>
    </div>`).join('') + (PAGES.length ? '' : '<div class="empty">No pages found for this job.</div>');
  $('#viewer').style.display = 'block';
  document.querySelectorAll('.pair').forEach(pair => {
    const p = PAGES[+pair.dataset.n], hl = pair.querySelector('.hlbox');
    pair.querySelectorAll('.col').forEach(el => {
      el.onmouseenter = () => { const b = p.cols[+el.dataset.i].b; Object.assign(hl.style, boxObj(b, p), { display: 'block' }); };
      el.onmouseleave = () => { hl.style.display = 'none'; };
    });
  });
  await document.fonts.ready; await useFont(VFONT[id] || fsel.value);
  poll();
  $('#viewer').scrollIntoView({ behavior: 'smooth' });
}
// dots / ellipses are a leader: their number is layout, so draw a leader that fills the space
const LEAD = /(?:[.\u2026\u00b7\u2025\u1801\u22ef\u2027\u2219\u30fb]\s*){2,}|[\u2026\u1801\u22ef]/g;   // a single '…' too: the OCR often shortens a leader
function colHtml(t) {
  const parts = t.split(LEAD), out = [];
  parts.forEach((s, k) => {
    if (s.trim()) out.push(`<span>${esc(s.trim())}</span>`);
    if (k < parts.length - 1) out.push('<i class="lead" title="……"></i>');
  });
  return out.join('');
}
const pct = (v, t) => (100 * v / t).toFixed(3) + '%';
function boxObj(b, p) { return { left: pct(b[0], p.w), top: pct(b[1], p.h), width: pct(b[2] - b[0], p.w), height: pct(b[3] - b[1], p.h) }; }
function box(b, p) { const o = boxObj(b, p); return `left:${o.left};top:${o.top};width:${o.width};height:${o.height}`; }
// font size: start from the column width, shrink until the text fits the column height
function fitAll() {
  document.querySelectorAll('.ocr').forEach(pg => {
    const cols = [...pg.querySelectorAll('.col')];
    if (!cols.length) return;
    const fits = (el, fs) => { el.style.fontSize = fs + 'px'; return el.firstElementChild.scrollHeight <= el.clientHeight + 1; };
    // 1) for every column: the largest size (up to its width) at which its text fits
    const best = cols.map(el => {
      const inn = el.firstElementChild; inn.style.transform = ''; inn.style.height = '100%';
      let lo = 4, hi = Math.max(6, el.clientWidth);
      if (fits(el, hi)) return hi;
      for (let k = 0; k < 12; k++) { const mid = (lo + hi) / 2; if (fits(el, mid)) lo = mid; else hi = mid; }
      return lo;
    });
    // 2) one size for the whole page (printed books use one size): the typical value
    const s = [...best].sort((a, b) => a - b), page = s[Math.floor(s.length / 2)];
    // 3) apply it; columns whose (OCR) text is too long are squeezed along the column, not shrunk
    cols.forEach(el => {
      const inn = el.firstElementChild;
      el.style.fontSize = Math.min(page, el.clientWidth * 1.15) + 'px';
      inn.style.transform = ''; inn.style.height = '100%';
      const need = inn.scrollHeight, have = el.clientHeight;
      if (need > have + 1) { inn.style.height = need + 'px'; inn.style.transform = `scaleY(${(have / need).toFixed(4)})`; }
    });
  });
}
document.fonts.load('20px mb', '\u182A').then(() => { if (current) fitAll(); });
let rt; window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(fitAll, 150); });
$('#zoom').oninput = e => { $('#vbody').style.width = e.target.value + '%'; $('#vbody').style.margin = '0 auto'; fitAll(); };
$('#copyall').onclick = async () => {
  const t = PAGES.map(p => p.cols.map(c => c.t).join('\n')).join('\n\n');
  await navigator.clipboard.writeText(t);
  $('#copyall').textContent = 'Copied ✓'; setTimeout(() => $('#copyall').textContent = 'Copy all text', 1500);
};
function closeV() { $('#viewer').style.display = 'none'; current = null; poll(); }
setInterval(poll, 2000); poll();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    win = os.name == "nt"
    ap.add_argument("--models", default=str(HERE.parent / "models"), help="folder with *.onnx / *.safetensors models")
    ap.add_argument("--font", default=str(HERE / "monbaiti.ttf") if (HERE / "monbaiti.ttf").exists()
                    else r"C:\Windows\Fonts\monbaiti.ttf")
    ap.add_argument("--lexicon", default=str(HERE / "lexicon.json"))
    ap.add_argument("--fonts", default=str(HERE.parent / "fonts"), help="folder with extra .ttf/.otf output fonts")
    ap.add_argument("--jobs", default=str(Path(os.environ.get("LOCALAPPDATA", Path.home())) / "MongolianOCR" / "jobs") if win
                    else str(Path.home() / "mongol" / "ocr_jobs"), help="where uploads and results are stored")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    CFG.update(models=a.models, font=str(Path(a.font).resolve()), jobs=a.jobs, fonts=a.fonts,
               lexicon=str(Path(a.lexicon).resolve()) if Path(a.lexicon).exists() else None)
    Path(a.jobs).mkdir(parents=True, exist_ok=True)
    load_jobs()
    threading.Thread(target=worker, daemon=True).start()
    print(f"Mongolian OCR UI: open http://localhost:{a.port} in your browser  (models: {a.models})")
    # Windows: only this PC (no firewall prompt); WSL: all interfaces so Windows can reach it
    app.run(host="127.0.0.1" if os.name == "nt" else "0.0.0.0", port=a.port, threaded=True)


if __name__ == "__main__":
    main()
