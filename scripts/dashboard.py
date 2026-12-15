"""Build the site if needed, then serve it and open the dashboard in a browser.

Usage: python scripts/dashboard.py [--build] [--port 8765]
Builds with the pinned MndSite release via npx; set MNDSITE to a local checkout to use it instead.
"""
import argparse
import functools
import http.server
import os
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
MNDSITE = "github:kotulc/mndsite#v0.5.0"  # pinned release, matching the Pages workflow
SOURCES = [ROOT / "docs", ROOT / "site", ROOT / "configs", ROOT / "mndsite.yaml"]


def newest(paths):
    """Latest modification time across files under the given paths."""
    times = [f.stat().st_mtime for p in paths for f in ([p] if p.is_file() else p.rglob("*"))]
    return max(times, default=0)


def stale():
    """True when the built site is missing or older than any source."""
    page = DIST / "dashboards" / "cell" / "index.html"
    return not page.exists() or page.stat().st_mtime < newest(SOURCES)


def build():
    """Build the site with the MndSite CLI: a local checkout if MNDSITE is set, else npx."""
    if local := os.environ.get("MNDSITE"):
        cli = Path(local).resolve() / "scripts" / "cli.js"
        if not cli.exists():
            sys.exit(f"MndSite CLI not found at {cli}")
        command = ["node", str(cli), "build"]
    else:
        command = [shutil.which("npx") or "npx", "--yes", MNDSITE, "build"]

    # Builds in this project's .mndsite/ workspace, using ./mndsite.yaml
    print(f"Building site with {command[-2]} (a minute or more on first run)...")
    subprocess.run(command, cwd=ROOT, check=True)


def serve(port):
    """Serve dist/ and open the dashboard page."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(DIST))
    url = f"http://localhost:{port}/dashboards/cell/"
    with http.server.ThreadingHTTPServer(("localhost", port), handler) as server:
        print(f"Dashboard at {url} (Ctrl+C to stop)")
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    """Rebuild when sources changed (or --build), then serve."""
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--build", action="store_true", help="rebuild even if up to date")
    args.add_argument("--port", type=int, default=8765)
    opts = args.parse_args()

    if opts.build or stale():
        build()
    serve(opts.port)


if __name__ == "__main__":
    main()
