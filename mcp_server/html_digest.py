"""Render the digest as a local HTML file with click-tracking links.

The solution: the HTML digest rewrites each arXiv link to route through a
tiny local HTTP server that logs the click, then redirects to the real URL.
The user just clicks paper links normally. The tracking is invisible.

When the user opens digest.html, a small embedded script starts a
lightweight server on localhost:9753. Each paper link points to
localhost:9753/click/<paper_id>, which:
  1. Appends the paper_id + timestamp to data/clicks.jsonl
  2. Redirects the browser to https://arxiv.org/abs/<paper_id>

If the local server isn't running (user opened the HTML directly without
python), links fall back to plain arXiv URLs via noscript/onerror handling.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path


TRACKER_PORT = 9753


def digest_markdown_to_html(
    markdown: str, paper_ids: list[str], data_dir: Path,
) -> str:
    """Convert digest markdown to HTML with tracking links."""
    # Rewrite arXiv links to tracked versions
    tracked_md = markdown
    for pid in paper_ids:
        plain_url = f"https://arxiv.org/abs/{pid}"
        tracked_url = f"http://localhost:{TRACKER_PORT}/click/{pid}"
        tracked_md = tracked_md.replace(plain_url, tracked_url)

    body_html = _md_to_html(tracked_md)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Research Digest</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    max-width: 720px;
    margin: 2rem auto;
    padding: 0 1rem;
    line-height: 1.6;
    color: #1a1a1a;
    background: #fafafa;
  }}
  h1 {{ font-size: 1.5rem; border-bottom: 1px solid #ddd; padding-bottom: 0.5rem; }}
  h3 {{ margin-top: 2rem; margin-bottom: 0.25rem; }}
  a {{ color: #0366d6; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  em {{ color: #555; }}
  strong {{ color: #1a1a1a; }}
  hr {{ border: none; border-top: 1px solid #e0e0e0; margin: 1.5rem 0; }}
  .tracker-note {{
    font-size: 0.8rem;
    color: #888;
    margin-top: 2rem;
    padding-top: 0.5rem;
    border-top: 1px solid #eee;
  }}
</style>
</head>
<body>
{body_html}
<div class="tracker-note">
  Paper clicks are tracked automatically when the companion server is running
  (<code>python click_server.py</code>). If not running, links open arXiv directly.
</div>
<script>
// Check if the click-tracking server is alive. If not, rewrite all tracked
// links back to plain arXiv URLs so the digest still works.
fetch("http://localhost:{TRACKER_PORT}/ping")
  .then(r => {{ if (!r.ok) throw new Error(); }})
  .catch(() => {{
    document.querySelectorAll('a[href*="localhost:{TRACKER_PORT}"]').forEach(a => {{
      const m = a.href.match(/\\/click\\/(.+)/);
      if (m) a.href = "https://arxiv.org/abs/" + m[1];
    }});
  }});
</script>
</body>
</html>"""


def _md_to_html(md: str) -> str:
    """Minimal markdown to HTML. Handles only what the digest uses."""
    lines = md.split("\n")
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# "):
            out.append(f"<h1>{html.escape(stripped[2:])}</h1>")
        elif stripped.startswith("### "):
            out.append(f"<h3>{html.escape(stripped[4:])}</h3>")
        elif stripped == "---":
            out.append("<hr>")
        elif stripped == "":
            out.append("")
        else:
            # Inline formatting
            processed = html.escape(stripped)
            processed = re.sub(
                r"\*\*(.+?)\*\*", r"<strong>\1</strong>", processed
            )
            processed = re.sub(r"\*(.+?)\*", r"<em>\1</em>", processed)
            # Links [text](url)
            processed = re.sub(
                r"\[([^\]]+)\]\(([^)]+)\)",
                r'<a href="\2">\1</a>',
                processed,
            )
            out.append(f"<p>{processed}</p>")
    return "\n".join(out)


def generate_click_server_script(data_dir: Path) -> str:
    """Generate a standalone Python script that serves as the click tracker."""
    return f'''#!/usr/bin/env python3
"""Click-tracking server for Research Digest.

Run this in the background before opening digest.html.
It logs which papers you click on and redirects to arXiv.

    python click_server.py

Runs on localhost:{TRACKER_PORT}. Stop with Ctrl+C.
"""

import json
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

DATA_DIR = Path("{data_dir}")
CLICKS_PATH = DATA_DIR / "clicks.jsonl"
PORT = {TRACKER_PORT}


class ClickHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/ping":
            self.send_response(200)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(b"ok")
            return

        if self.path.startswith("/click/"):
            paper_id = self.path[len("/click/"):]
            # Log the click
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            with CLICKS_PATH.open("a") as f:
                event = {{
                    "paper_id": paper_id,
                    "timestamp": time.time(),
                    "strength": 1.0,
                }}
                f.write(json.dumps(event) + "\\n")
            print(f"  click: {{paper_id}}")
            # Redirect to arXiv
            self.send_response(302)
            self.send_header("Location", f"https://arxiv.org/abs/{{paper_id}}")
            self.end_headers()
            return

        self.send_response(404)
        self.end_headers()

    def log_message(self, format, *args):
        pass  # suppress default logging


if __name__ == "__main__":
    print(f"Click tracker running on http://localhost:{{PORT}}")
    print(f"Logging to {{CLICKS_PATH}}")
    print("Open digest.html in your browser. Ctrl+C to stop.")
    HTTPServer(("127.0.0.1", PORT), ClickHandler).serve_forever()
'''
