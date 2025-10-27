from __future__ import annotations
import os
import io
import base64
from typing import List, Dict, Any, Optional
from PIL import Image


class EpisodeRecorder:
    def __init__(self, run_dir: str, episode: int, tag: str = ""):
        self.run_dir = run_dir
        self.episode = episode
        self.tag = tag
        self.ep_dir = os.path.join(run_dir, "episodes", f"ep_{episode:04d}")
        os.makedirs(self.ep_dir, exist_ok=True)
        self.frames: List[str] = []
        self.captions: List[str] = []

    def add_frame(self, frame_b64: str, caption: Optional[str] = None) -> None:
        if not frame_b64:
            return
        # frame_b64 may be a data URL
        if frame_b64.startswith("data:image"):
            _, b64 = frame_b64.split(",", 1)
        else:
            b64 = frame_b64
        img_bytes = base64.b64decode(b64)
        im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        idx = len(self.frames)
        fname = f"frame_{idx:04d}.png"
        fpath = os.path.join(self.ep_dir, fname)
        im.save(fpath)
        self.frames.append(fname)
        self.captions.append(caption or "")

    def finalize(self) -> None:
        # Build GIF
        if not self.frames:
            return
        images = []
        for fname in self.frames:
            path = os.path.join(self.ep_dir, fname)
            images.append(Image.open(path).convert("P"))
        gif_path = os.path.join(self.ep_dir, "episode.gif")
        try:
            images[0].save(gif_path, save_all=True, append_images=images[1:], duration=120, loop=0)
        except Exception:
            pass
        # Build HTML
        html_path = os.path.join(self.ep_dir, "index.html")
        with open(html_path, "w", encoding="utf-8") as f:
            f.write("<html><head><meta charset='utf-8'><title>Episode {}</title></head><body>\n".format(self.episode))
            if self.tag:
                f.write(f"<h3>Episode {self.episode} - {self.tag}</h3>\n")
            else:
                f.write(f"<h3>Episode {self.episode}</h3>\n")
            if os.path.exists(gif_path):
                f.write(f"<p><img src='episode.gif' style='image-rendering: pixelated;'></p>\n<hr/>")
            for fname, cap in zip(self.frames, self.captions):
                f.write(f"<div><img src='{fname}' style='image-rendering: pixelated;'><br><small>{cap}</small></div><hr/>\n")
            f.write("</body></html>")

