"""Demo-only: a local upload page (127.0.0.1 only). Choose a photo in the browser, press Run, read the result on the
same page. Needs nothing beyond the standard library. The models stay loaded between photos."""
import html
import os
import re
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

PAGE = """<!doctype html><meta charset=utf-8><title>Obstacle list demo</title>
<style>body{font:16px system-ui,sans-serif;margin:24px;background:#fafafa;color:#111;max-width:1500px}
h2{margin:0 0 4px}.t{color:#555;margin:0 0 16px}.bar{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
button{font:inherit;padding:8px 18px;border:0;border-radius:6px;background:#1f5fbf;color:#fff;cursor:pointer}
button:disabled{background:#999;cursor:wait}label.f{padding:8px 14px;border:1px solid #888;border-radius:6px;cursor:pointer;background:#fff}
#prev{max-height:110px;border:1px solid #ccc;display:none}iframe{width:100%;height:78vh;border:1px solid #ccc;background:#fff;display:none}</style>
<h2>Distance-aware obstacle list (live demo)</h2>
<p class=t>Choose a photo of a room, press Run, and wait about two minutes (the models run on this laptop's CPU).</p>
<div class=bar>
<label class=f for=file>Choose photo</label><input id=file type=file accept="image/*" style="display:none">
<span id=name>no file chosen</span><img id=prev>
<label><input type=radio name=mode value=standard checked> standard (as evaluated)</label>
<label><input type=radio name=mode value=clean> clean (threshold 0.4, one label per box, distances &times;0.729)</label>
<button id=go disabled>Run</button></div>
<p id=msg class=t></p><iframe id=out></iframe>
<script>
const f=document.getElementById('file'),go=document.getElementById('go'),msg=document.getElementById('msg'),out=document.getElementById('out');
f.onchange=()=>{const x=f.files[0];if(!x)return;document.getElementById('name').textContent=x.name;go.disabled=false;
 const p=document.getElementById('prev');p.src=URL.createObjectURL(x);p.style.display='inline-block'};
go.onclick=async()=>{const x=f.files[0];if(!x)return;go.disabled=true;out.style.display='none';
 const mode=document.querySelector('input[name=mode]:checked').value,t0=Date.now();
 const tick=setInterval(()=>{msg.textContent='Working... '+Math.round((Date.now()-t0)/1000)+' s (detector and depth, then the language model)'},500);
 try{const r=await fetch('/run?mode='+mode+'&name='+encodeURIComponent(x.name),{method:'POST',body:x});
  const h=await r.text();if(!r.ok)throw new Error(h);out.srcdoc=h;out.style.display='block';msg.textContent='Done in '+Math.round((Date.now()-t0)/1000)+' s.'}
 catch(e){msg.textContent='Error: '+e.message}finally{clearInterval(tick);go.disabled=false}};
</script>"""


def serve(run_fn, set_mode, port=8000, out_root="demo_out", open_browser=True, max_mb=30):
    """run_fn(path, outdir) -> path of the result page (index.html). set_mode(name) applies the variant."""
    os.makedirs(out_root, exist_ok=True)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="text/html; charset=utf-8"):
            b = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._send(200, PAGE) if self.path.split("?")[0] == "/" else self._send(404, "not found")

        def do_POST(self):
            if not self.path.startswith("/run"):
                return self._send(404, "not found")
            q = dict(re.findall(r"[?&](\w+)=([^&]*)", self.path))
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0 or n > max_mb * 1_000_000:
                return self._send(400, f"photo missing or larger than {max_mb} MB")
            raw = self.rfile.read(n)
            from urllib.parse import unquote
            name = re.sub(r"[^\w.\-]", "_", unquote(q.get("name", "photo.jpg")))[-60:] or "photo.jpg"
            stem = time.strftime("%H%M%S_") + os.path.splitext(name)[0]
            folder = os.path.join(out_root, stem)
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, name)
            open(path, "wb").write(raw)
            try:
                set_mode(q.get("mode", "standard"))
                page = run_fn(path, folder)
                self._send(200, open(page, encoding="utf-8").read() if page else "<p>No result page was written.</p>")
            except Exception as e:      # show the problem on the page instead of killing the server
                print("ERROR:", repr(e), flush=True)
                self._send(500, "The run failed: " + html.escape(repr(e)))

    srv = HTTPServer(("127.0.0.1", port), H)
    url = f"http://127.0.0.1:{port}/"
    print(f"\nDemo page ready: {url}   (Ctrl+C to stop)", flush=True)
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
