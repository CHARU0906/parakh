"""Download the model and test videos (about 160 MB) and check they are the expected files.

    python -m parakh.download
"""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

UT = "https://www.jpjodoin.com/urbantracker/dataset"
FILES = {
    "models/yolox_s.onnx": ("https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
                            "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"),
    "videos/cuttack.webm": ("https://upload.wikimedia.org/wikipedia/commons/6/6d/Moving_vehicles_in_Link_road%2C_Cuttack%2C_Odisha.webm",
                            "3e35d10f72a75c9360007bfe8666995c46ee8fd67e1f771cb46bb1bf4167de2f"),
    "videos/stmarc_video.avi": (f"{UT}/stmarc/stmarc_video.avi", "c9d41baf1bbc221b8dc8a682edba1782b89ef5487235e5abe2b4147748da7e31"),
    "videos/rouen_video.avi": (f"{UT}/rouen/rouen_video.avi", "1604fb168ef88e8fc1cde7be28416433bfff9cf23c3053eebb107edb39238bdd"),
    "videos/sherbrooke_video.avi": (f"{UT}/sherbrooke/sherbrooke_video.avi", "ead4eada5a281e6a5054ea325abe939549e6440807a27c731aa9d54a4a0b71ef"),
}
LABELS = {"stmarc": "6fd4f47e520e0cffcb240cc3bf21a3a64769b67c1cd15f0826ee71199e338f72",
          "rouen": "580a64d01b1f2185e9bea111f7ed3aa475421cf43c708a4847bfbd153710b4b1",
          "sherbrooke": "7d7e12020ec5b17f5bbb35e1de3bb0ec67c9efccbe7fe7e4a3c04af5ddce83fd"}


def fetch(url, sha):
    print("downloading", url)
    req = urllib.request.Request(url, headers={"User-Agent": "parakh/1.0"})
    data = urllib.request.urlopen(req, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise SystemExit(f"{url} is not the file we tested with, so it was not saved.")
    return data


def main():
    for path, (url, sha) in FILES.items():
        path = Path(path)
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(fetch(url, sha))
    for name, sha in LABELS.items():
        if not Path(f"videos/{name}_gt_cars.sqlite").exists():
            z = zipfile.ZipFile(io.BytesIO(fetch(f"{UT}/{name}/{name}_annotations.zip", sha)))
            for member in z.namelist():
                file = Path(member).name                         # never trust paths inside a zip
                if file.startswith(f"{name}_gt_") and file.endswith(".sqlite"):
                    Path("videos", file).write_bytes(z.read(member))
    print("ready")


if __name__ == "__main__":
    main()
