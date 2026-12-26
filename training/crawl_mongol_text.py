"""
Collect traditional-Mongolian text from a website into a plain .txt file.

Polite by design: obeys robots.txt, waits between requests, stays on the start
site, stops after --max-pages, and can be stopped (Ctrl+C) and resumed later.

Keeps only text lines that are mostly traditional Mongolian:
  - Unicode Mongolian (U+1800-U+18AF)        -> <out>.txt
  - Menksoft private-use encoding (U+E234-E34F) -> <out>_menksoft.txt (convert later)

Usage:
  pip install requests beautifulsoup4 pymupdf
  python crawl_mongol_text.py http://www.mongolcnr.cn/ --out mongolcnr --max-pages 3000

  # numbered pages (e.g. journal issues 1..1600) + text from linked PDFs:
  python crawl_mongol_text.py --template "https://nom.imu.edu.cn/en/journals/issue/{}/" --range 1 1600 \
         --include "/journals/" --pdf --out imu_journals --max-pages 20000
"""
import argparse, hashlib, json, re, sys, time
from collections import deque
from pathlib import Path
from urllib.parse import urljoin, urldefrag, urlparse
from urllib import robotparser

import requests
from bs4 import BeautifulSoup

UA = "MongolianTextCollector/1.0 (personal OCR research; contact via site owner)"
MONG = re.compile(r"[᠀-᢯]")
MENK = re.compile(r"[-]")
SKIP_EXT = re.compile(r"\.(jpg|jpeg|png|gif|webp|svg|mp3|mp4|avi|flv|wav|zip|rar|7z|exe|apk|css|js|ico|woff2?|ttf|doc|docx|xls|xlsx)$", re.I)


def pdf_text(data):
    import fitz  # pymupdf
    doc = fitz.open(stream=data, filetype="pdf")
    return "\n".join(page.get_text() for page in doc)


def mongol_lines(text, pattern, min_chars):
    for line in re.split(r"[\r\n]+", text):
        line = re.sub(r"\s+", " ", line).strip()
        n = len(pattern.findall(line))
        letters = len(re.findall(r"\w", line)) or 1
        if n >= min_chars and n / letters >= 0.5:
            yield line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start", nargs="*", help="start URL(s)")
    ap.add_argument("--template", default=None, help="URL with {} for a number, e.g. .../issue/{}/")
    ap.add_argument("--range", nargs=2, type=int, default=None, metavar=("FROM", "TO"),
                    help="numbers to put into --template (inclusive)")
    ap.add_argument("--pdf", action="store_true", help="also download linked PDFs and extract their text")
    ap.add_argument("--out", default="mongol_text", help="output name (without .txt)")
    ap.add_argument("--max-pages", type=int, default=2000)
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between requests (be polite)")
    ap.add_argument("--min-chars", type=int, default=15, help="min Mongolian letters per kept line")
    ap.add_argument("--insecure", action="store_true",
                    help="skip SSL certificate check (for sites with a broken certificate chain)")
    ap.add_argument("--include", default=None, help="only follow URLs matching this regex")
    a = ap.parse_args()

    out_txt = Path(a.out + ".txt")
    out_menk = Path(a.out + "_menksoft.txt")
    state_f = Path(a.out + "_state.json")

    if a.template and a.range:
        a.start = list(a.start) + [a.template.format(i) for i in range(a.range[0], a.range[1] + 1)]
    if not a.start:
        sys.exit("give start URL(s) or --template with --range")
    hosts = {urlparse(u).netloc for u in a.start}
    state = json.loads(state_f.read_text()) if state_f.exists() else {}
    seen = set(state.get("seen", []))
    queue = deque(state.get("queue", a.start))
    hashes = set(state.get("hashes", []))
    done = state.get("done", 0)

    robots = {}

    def allowed(url):
        host = urlparse(url).scheme + "://" + urlparse(url).netloc
        if host not in robots:
            rp = robotparser.RobotFileParser(host + "/robots.txt")
            try:
                rp.read()
            except Exception:
                rp = None          # robots.txt unreachable -> treat as allowed, but stay polite
            robots[host] = rp
        rp = robots[host]
        return rp is None or rp.can_fetch(UA, url)

    s = requests.Session()
    s.headers["User-Agent"] = UA
    if a.insecure:
        import urllib3
        urllib3.disable_warnings()
        s.verify = False
    n_lines = 0
    f_txt = out_txt.open("a", encoding="utf-8")
    f_menk = out_menk.open("a", encoding="utf-8")

    def save_state():
        state_f.write_text(json.dumps({"seen": list(seen), "queue": list(queue),
                                       "hashes": list(hashes), "done": done}))

    try:
        while queue and done < a.max_pages:
            url = queue.popleft()
            if url in seen:
                continue
            seen.add(url)
            if not allowed(url):
                print("  skip (not allowed by the site's robots.txt)", url, flush=True)
                continue
            try:
                r = s.get(url, timeout=20)
            except requests.RequestException as e:
                print("  skip", url, e.__class__.__name__, str(e)[:150], flush=True)
                continue
            done += 1
            ctype = r.headers.get("Content-Type", "html").lower()
            soup = None
            if r.status_code != 200:
                print(f"[{done}] HTTP {r.status_code}  {url}", flush=True)
                time.sleep(a.delay)
                continue
            if "pdf" in ctype or url.lower().endswith(".pdf"):
                if not a.pdf:
                    continue
                try:
                    text = pdf_text(r.content)
                except Exception as e:
                    print("  pdf error", url, e)
                    continue
            elif "html" in ctype:
                r.encoding = r.encoding if r.encoding and r.encoding.lower() != "iso-8859-1" else r.apparent_encoding
                soup = BeautifulSoup(r.text, "html.parser")
                for tag in soup(["script", "style", "noscript"]):
                    tag.decompose()
                text = soup.get_text("\n")
            else:
                continue
            new = 0
            for pat, fh in ((MONG, f_txt), (MENK, f_menk)):
                for line in mongol_lines(text, pat, a.min_chars):
                    h = hashlib.md5(line.encode()).hexdigest()
                    if h in hashes:
                        continue
                    hashes.add(h)
                    fh.write(line + "\n")
                    new += 1
            n_lines += new
            for link in (soup.find_all("a", href=True) if soup is not None else []):
                u = urldefrag(urljoin(url, link["href"]))[0]
                if urlparse(u).scheme not in ("http", "https") or urlparse(u).netloc not in hosts:
                    continue
                if SKIP_EXT.search(urlparse(u).path) or u in seen:
                    continue
                if u.lower().endswith(".pdf") and not a.pdf:
                    continue
                if a.include and not re.search(a.include, u) and not u.lower().endswith(".pdf"):
                    continue
                queue.append(u)
            print(f"[{done}/{a.max_pages}] +{new:3d} lines (total {n_lines})  queue {len(queue)}  {url}", flush=True)
            if done % 25 == 0:
                f_txt.flush(); f_menk.flush(); save_state()
            time.sleep(a.delay)
    except KeyboardInterrupt:
        print("\nstopped - run the same command again to resume")
    finally:
        f_txt.close(); f_menk.close(); save_state()
        chars = sum(len(MONG.findall(l)) for l in out_txt.open(encoding="utf-8")) if out_txt.exists() else 0
        print(f"\n{out_txt}: {chars:,} Mongolian characters so far.  Menksoft lines (if any): {out_menk}")


if __name__ == "__main__":
    main()
