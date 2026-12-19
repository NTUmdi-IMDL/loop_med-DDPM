"""
從 DataverseNL 官方 API 下載 WMH 2017，只抓需要的 510 個檔案（T1、FLAIR、病灶標註，約 1.7 GB）。
中斷後重跑會跳過已完成的檔案；每個檔案都會核對官方的 SHA-1。

資料授權：CC BY-NC 4.0，限非商業用途。使用時請引用 Kuijf et al., IEEE TMI 2019。
"""
import hashlib
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "https://dataverse.nl"
DOI = "doi:10.34894/AECRSD"
WANT = re.compile(r"^(training|test)/.+/(pre/(T1|FLAIR)|wmh)\.nii\.gz$")


def fetch(url, timeout=120):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=timeout)


def sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def local_path(root, remote):
    # 原始資料夾名稱結尾有句點，Windows 不支援，所以改名
    return root / remote.replace("Philips_VU .PETMR_01.", "Philips_VU_PETMR_01")


def get(root, item):
    path, size = local_path(root, item["path"]), item["size"]
    if path.exists() and path.stat().st_size == size and sha1(path) == item["sha1"]:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(5):
        try:
            with fetch(f"{BASE}/api/access/datafile/{item['id']}") as r, open(part, "wb") as f:
                while block := r.read(1 << 20):
                    f.write(block)
            if sha1(part) != item["sha1"]:
                raise OSError("檢查碼不符")
            part.replace(path)
            return
        except OSError as e:
            error = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{item['path']}：{error}")


def main(root):
    root = Path(root)
    print("讀取官方檔案清單...")
    with fetch(f"{BASE}/api/datasets/:persistentId/versions/:latest/files?persistentId={DOI}") as r:
        data = json.load(r)["data"]
    items = []
    for x in data:
        path = f"{x.get('directoryLabel', '')}/{x['dataFile']['filename']}"
        if WANT.match(path):
            d = x["dataFile"]
            items.append({"path": path, "id": d["id"], "size": d["filesize"], "sha1": d["checksum"]["value"]})
    if len(items) != 510:
        raise SystemExit(f"預期 510 個檔案，清單上卻有 {len(items)} 個，先不下載。")
    total, done, failed = sum(i["size"] for i in items), 0, []
    print(f"共 {len(items)} 個檔案，{total / 1e9:.2f} GB，存到 {root.resolve()}")
    with ThreadPoolExecutor(3) as pool:
        jobs = {pool.submit(get, root, i): i for i in items}
        for n, job in enumerate(as_completed(jobs), 1):
            try:
                job.result()
                done += jobs[job]["size"]
            except Exception as e:
                failed.append(str(e))
            if n % 10 == 0 or n == len(items):
                print(f"  {n}/{len(items)} 個檔案，{done / 1e9:.2f}/{total / 1e9:.2f} GB", flush=True)
    if failed:
        print("\n".join(failed[:10]))
        raise SystemExit(f"有 {len(failed)} 個檔案失敗，請再執行一次，會從缺少的檔案繼續。")
    print("下載完成，510 個檔案的檢查碼全部正確。")


if __name__ == "__main__":
    main(sys.argv[1])
