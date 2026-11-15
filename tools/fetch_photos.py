"""Download openly licensed food photos for every dish (run this on YOUR machine, with internet).

    python -m tools.fetch_photos              # fetch photos for dishes that have none yet
    python -m tools.fetch_photos --only masala_dosa --force
    python -m tools.fetch_photos --dry-run    # show what would be chosen, download nothing

Source: Wikimedia Commons (free API, no key). Only CC0 / public domain / CC BY / CC BY-SA files
are accepted (NonCommercial and NoDerivatives are skipped). Photos are square-cropped to 640px and
saved to assets/dishes/<dish_id>.jpg. Required attribution is written to assets/dishes/CREDITS.md,
so keep that file with your project and mention it in your report.

Always eyeball the results: search can pick a wrong image. Replace any photo by dropping your own file
named <dish_id>.jpg into assets/dishes/ and re-running without --force.
"""
from __future__ import annotations

import argparse
import html
import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets" / "dishes"
API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "MoodMunchCapstone/1.0 (student project; contact: see README)"}
OK_LICENSE = re.compile(r"^(cc0|public domain|pd|cc[- ]by(?![- ]?(nc|nd))(?:[- ]sa)?)\b", re.I)
SIZE = 640


def strip_tags(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def license_ok(name: str) -> bool:
    n = (name or "").strip().lower()
    return bool(OK_LICENSE.match(n)) and "nc" not in n.split() and "-nc" not in n and "-nd" not in n


def pick_candidate(pages: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Choose the best usable image from a Commons API 'pages' dict (pure function, unit-tested)."""
    best, best_score = None, -1.0
    for page in pages.values():
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata") or {}
        lic = (meta.get("LicenseShortName") or {}).get("value", "")
        if not license_ok(lic) or info.get("mime") not in ("image/jpeg", "image/png"):
            continue
        w, h = info.get("width", 0), info.get("height", 0)
        if min(w, h) < 500 or not info.get("thumburl"):
            continue
        ratio = max(w, h) / max(1, min(w, h))
        score = 10 - ratio * 2 + min(w, h) / 1000 - page.get("index", 9) * 0.1  # square-ish, big, top-ranked
        if score > best_score:
            best_score = score
            best = {
                "title": page.get("title", ""), "url": info["thumburl"], "page": info.get("descriptionurl", ""),
                "license": lic, "author": strip_tags((meta.get("Artist") or {}).get("value", "")) or "Unknown",
            }
    return best


def search(query: str) -> Optional[Dict[str, Any]]:
    params = {
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6, "gsrlimit": 12,
        "gsrsearch": f"{query} food filetype:bitmap", "prop": "imageinfo",
        "iiprop": "url|extmetadata|size|mime", "iiurlwidth": 900,
    }
    r = requests.get(API, params=params, headers=HEADERS, timeout=20)
    r.raise_for_status()
    return pick_candidate((r.json().get("query") or {}).get("pages") or {})


def save_square(content: bytes, dest: Path) -> None:
    from PIL import Image  # pillow

    img = Image.open(io.BytesIO(content)).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((SIZE, SIZE))
    img.save(dest, "JPEG", quality=85, optimize=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma separated dish ids")
    ap.add_argument("--force", action="store_true", help="replace existing photos")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    dishes = json.load(open(ROOT / "data" / "dishes.json", encoding="utf-8"))
    only = set(args.only.split(",")) if args.only else None
    ASSETS.mkdir(parents=True, exist_ok=True)
    credits_path = ASSETS / "CREDITS.md"
    credits: Dict[str, str] = {}
    if credits_path.exists():
        for line in credits_path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"- \*\*(\S+)\*\*", line)
            if m:
                credits[m.group(1)] = line
    ok = failed = skipped = 0
    for d in dishes:
        if only and d["id"] not in only:
            continue
        dest = ASSETS / f"{d['id']}.jpg"
        if dest.exists() and not args.force:
            skipped += 1
            continue
        try:
            cand = search(d.get("photo_query") or d["name"])
            if not cand:
                print(f"  - {d['id']}: no suitable openly licensed photo found"); failed += 1
                continue
            print(f"  + {d['id']}: {cand['title']} [{cand['license']}]")
            if not args.dry_run:
                resp = requests.get(cand["url"], headers=HEADERS, timeout=30)
                resp.raise_for_status()
                save_square(resp.content, dest)
                credits[d["id"]] = (f"- **{d['id']}** — {d['name']}: \"{cand['title']}\" by {cand['author']}, "
                                    f"{cand['license']}, <{cand['page']}>")
            ok += 1
        except Exception as exc:  # noqa: BLE001  one bad dish must not stop the batch
            print(f"  ! {d['id']}: {exc}"); failed += 1
        time.sleep(1.0)  # be polite to Wikimedia
    if not args.dry_run and credits:
        credits_path.write_text("# Photo credits\n\nImages from Wikimedia Commons under the licences shown "
                                "(CC BY / CC BY-SA require this attribution).\n\n" +
                                "\n".join(credits[k] for k in sorted(credits)) + "\n", encoding="utf-8")
    print(f"done: {ok} fetched, {skipped} already present, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
