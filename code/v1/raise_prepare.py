"""Download RAISE-1k NEFs one at a time, develop, keep two 448 crops, delete the NEF. Resumable."""
import csv, random, json, hashlib, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import rawpy
from PIL import Image

R = Path(__file__).resolve().parents[2] / "outputs/raise"
CROP = 448

def center(im):
    w, h = im.size; l, t = (w - CROP) // 2, (h - CROP) // 2
    return im.crop((l, t, l + CROP, t + CROP))

def one(k, name, url):
    js = R / "meta" / f"{k:04d}.json"
    if js.exists():
        return
    nef = R / "tmp" / f"{name}.NEF"
    try:
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    want = int(r.headers["Content-Length"]); b = r.read()
                assert len(b) == want; break
            except Exception:
                if attempt == 3: raise
        nef.write_bytes(b)
        with rawpy.imread(str(nef)) as raw:
            rgb = raw.postprocess(demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD, use_camera_wb=True,
                                  no_auto_bright=True, output_color=rawpy.ColorSpace.sRGB, output_bps=8)
        im = Image.fromarray(rgb); s = CROP / min(im.size)
        ds = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        center(im).save(R / "native" / f"{k:04d}.png"); center(ds).save(R / "ds448" / f"{k:04d}.png")
        js.write_text(json.dumps(dict(k=k, name=name, size=im.size, ds=ds.size, sha256=hashlib.sha256(b).hexdigest())))
    except Exception as e:
        print("FAIL", k, name, repr(e)[:150], flush=True)
    finally:
        nef.unlink(missing_ok=True)

if __name__ == "__main__":
    for d in ["meta", "tmp", "native", "ds448"]:
        (R / d).mkdir(parents=True, exist_ok=True)
    rows = [(r["File"], r["NEF"]) for r in csv.DictReader(open(R / "src/RAISE_1k.csv", encoding="utf-8", errors="replace"))]
    rows = sorted(set(rows)); random.Random(0).shuffle(rows)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(rows)
    print(len(rows), "files")
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda x: one(x[0], *x[1]), list(enumerate(rows))[:n]))
    print("done", len(list((R / "meta").glob("*.json"))))
