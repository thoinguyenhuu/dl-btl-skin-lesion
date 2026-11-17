# -*- coding: utf-8 -*-
"""Tai va kiem chung bo test ISIC 2019 (resize 256x256) va PAD-UFES-20 tren Colab.

Khong luu anh goc 3.6GB lau dai: tai zip -> resize (256, 256) song song -> xoa zip.
Dong thoi kiem du so luong:
- ISIC Test: 8.238 anh goc, khop du 6.191 anh non-UNK trong split.csv
- PAD-UFES-20: 2.298 anh PNG + metadata.csv khop 100%
"""
import argparse
import concurrent.futures
import csv
import glob
import os
import shutil
import urllib.request
import zipfile

from PIL import Image


def prep_isic_test(split_csv: str, out_dir: str, tmp_zip: str = "/content/ISIC_2019_Test_Input.zip"):
    os.makedirs(out_dir, exist_ok=True)
    needed = {r["image"] for r in csv.DictReader(open(split_csv)) if r["fold"] == "test"}
    existing = {os.path.splitext(f)[0] for f in os.listdir(out_dir) if f.endswith(".jpg")}
    if needed.issubset(existing) and len(existing) >= 8238:
        print(f"ISIC test 256px da co san ({len(existing)} anh)")
        return

    url = "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Test_Input.zip"
    if not os.path.exists(tmp_zip):
        print("Dang tai ISIC_2019_Test_Input.zip (3.6GB)...")
        urllib.request.urlretrieve(url, tmp_zip)

    with zipfile.ZipFile(tmp_zip) as zf:
        members = [m for m in zf.namelist()
                   if m.lower().endswith(".jpg") and not m.startswith("__MACOSX")
                   and not os.path.basename(m).startswith("._")]
        print(f"Tim thay {len(members)} anh trong zip test (ky vong 8238)")
        assert len(members) == 8238, f"So anh test khong khop: {len(members)}"

    def _resize_one(member):
        name = os.path.basename(member)
        dst = os.path.join(out_dir, name)
        if os.path.exists(dst):
            return
        with zipfile.ZipFile(tmp_zip) as zf:
            with zf.open(member) as fp:
                # Resize (256, 256) giong bo train nischaydnk
                img = Image.open(fp).convert("RGB").resize((256, 256), Image.BILINEAR)
                img.save(dst, quality=95)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_resize_one, members))

    os.remove(tmp_zip)
    existing = {os.path.splitext(f)[0] for f in os.listdir(out_dir) if f.endswith(".jpg")}
    missing = needed - existing
    assert not missing, f"Thieu {len(missing)} anh test non-UNK!"
    print(f"ISIC test OK: {len(existing)} anh 256x256 tai {out_dir} (khop du {len(needed)} non-UNK)")


def prep_pad_ufes(out_dir: str, kaggle_ref: str = "mahdavi1202/skin-cancer"):
    meta_dst = os.path.join(out_dir, "metadata.csv")
    img_dir = os.path.join(out_dir, "images")
    if os.path.exists(meta_dst) and os.path.isdir(img_dir) and len(os.listdir(img_dir)) == 2298:
        print("PAD-UFES-20 da co san (2298 anh)")
        return

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)
    raw_dir = os.path.join(out_dir, "_raw")
    os.makedirs(raw_dir, exist_ok=True)

    import subprocess
    print(f"Dang tai PAD-UFES-20 ({kaggle_ref})...")
    subprocess.run(["kaggle", "datasets", "download", "-q", "-d", kaggle_ref, "-p", raw_dir, "--unzip"], check=True)

    csvs = glob.glob(os.path.join(raw_dir, "**", "*metadata*.csv"), recursive=True)
    assert csvs, f"Khong tim thay metadata.csv trong {raw_dir}"
    shutil.copy2(csvs[0], meta_dst)

    pngs = glob.glob(os.path.join(raw_dir, "**", "*.png"), recursive=True)
    print(f"Tim thay {len(pngs)} anh PNG (ky vong 2298)")
    assert len(pngs) == 2298, f"So anh PAD-UFES-20 khong dung 2298: {len(pngs)}"
    for p in pngs:
        dst = os.path.join(img_dir, os.path.basename(p))
        if not os.path.exists(dst):
            shutil.move(p, dst)

    shutil.rmtree(raw_dir, ignore_errors=True)
    rows = list(csv.DictReader(open(meta_dst)))
    existing = set(os.listdir(img_dir))
    missing = [r["img_id"] for r in rows if r["img_id"] not in existing]
    assert not missing, f"PAD metadata thieu anh: {missing[:5]}"
    print(f"PAD-UFES-20 OK: {len(rows)} dong metadata, {len(existing)} anh tai {img_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="data/split.csv")
    ap.add_argument("--isic_test_dir", default="data/isic2019_256_test")
    ap.add_argument("--pad_dir", default="data/pad_ufes_20")
    ap.add_argument("--only", choices=["all", "test", "pad"], default="all")
    args = ap.parse_args()

    if args.only in ("all", "test"):
        prep_isic_test(args.split, args.isic_test_dir)
    if args.only in ("all", "pad"):
        prep_pad_ufes(args.pad_dir)


if __name__ == "__main__":
    main()
