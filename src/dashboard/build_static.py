"""Copy the dashboard to docs/dashboard/ so GitHub Pages can serve it without server.py (mock session in the browser).

    python src/dashboard/build_static.py        # then commit docs/dashboard/

Pages: repo Settings -> Pages -> Deploy from branch -> main, /docs. URL: https://<owner>.github.io/<repo>/dashboard/
The Isaac Sim picture-in-picture plays docs/videos/isaac_episode.mp4 if it is there (make it with sim_video.py).
"""
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "docs" / "dashboard"

if __name__ == "__main__":
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    shutil.copy2(HERE / "index.html", OUT / "index.html")
    for f in (HERE / "assets").iterdir():
        shutil.copy2(f, OUT / "assets" / f.name)
    print(f"-> {OUT}")
