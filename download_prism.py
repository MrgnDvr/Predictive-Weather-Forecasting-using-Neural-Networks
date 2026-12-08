"""
Download PRISM daily precipitation and extract an 11x11 window around a point.

Run from a terminal:   python download_prism.py
Safe to stop (Ctrl+C) and restart: days that already have a .npy are skipped.
"""
import io
import random
import shutil
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.io import MemoryFile
from rasterio.transform import xy
from rasterio.warp import transform
from rasterio.windows import Window
from tqdm import tqdm

# ---------------------------------------------------------------- configuration
# Set explicitly so the script finds the same data folder no matter where it is
# launched from. This must match the folder that already contains your "data" dir.
PROJECT_DIR = Path(r"C:\Users\morga")

LOCATION_NAME = "buttermilks"
CENTER_LAT = 37.327655
CENTER_LON = -118.575566
GRID_SIZE = 11

START_DATE = datetime(1981, 1, 1)
END_DATE = datetime(2025, 12, 31)

WINTER_ONLY = False     # Dec/Jan/Feb only, with winters visited in shuffled order
SEED = 42

MIN_SECONDS_BETWEEN_REQUESTS = 1.5   # raise this if you start seeing 429/503 errors
MAX_RETRIES = 5
MIN_FREE_GB = 5
MAX_CONSECUTIVE_FAILURES = 5
DELETE_ZIPS_AFTER_EXTRACT = True
# ---------------------------------------------------------------------------

ZIP_DIR = PROJECT_DIR / "data" / "raw" / "prism" / "daily"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed" / f"{LOCATION_NAME}_{GRID_SIZE}x{GRID_SIZE}"
ZIP_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

session = requests.Session()
_last_request_time = 0.0


def folder_size_mb(folder, pattern="*"):
    return sum(f.stat().st_size for f in folder.glob(pattern) if f.is_file()) / 1e6


def free_disk_gb(path):
    return shutil.disk_usage(path).free / 1e9


def wait_for_rate_limit():
    """Sleep only as long as needed to keep MIN_SECONDS_BETWEEN_REQUESTS."""
    global _last_request_time
    elapsed = time.monotonic() - _last_request_time
    if elapsed < MIN_SECONDS_BETWEEN_REQUESTS:
        time.sleep(MIN_SECONDS_BETWEEN_REQUESTS - elapsed)
    _last_request_time = time.monotonic()


def download_prism_daily(date):
    date_str = date.strftime("%Y%m%d")
    zip_path = ZIP_DIR / f"{date_str}.zip"
    if zip_path.exists():
        return zip_path

    url = f"https://services.nacse.org/prism/data/get/us/4km/ppt/{date_str}"

    for attempt in range(1, MAX_RETRIES + 1):
        wait_for_rate_limit()
        try:
            response = session.get(url, timeout=300)
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {response.status_code}")
            response.raise_for_status()
            if not zipfile.is_zipfile(io.BytesIO(response.content)):
                raise RuntimeError(f"Not a ZIP for {date_str}: {response.text[:300]}")
            break
        except (requests.RequestException, RuntimeError) as error:
            if attempt == MAX_RETRIES:
                raise
            backoff = 5 * 2 ** attempt
            print(f"\n{date_str} attempt {attempt} failed ({error}); retrying in {backoff}s")
            time.sleep(backoff)

    # Write to a temp name first so an interrupted run never leaves a half-written ZIP
    tmp_path = zip_path.with_suffix(".part")
    tmp_path.write_bytes(response.content)
    tmp_path.replace(zip_path)
    return zip_path


def extract_prism_daily(date):
    """Extract one daily GRID_SIZE x GRID_SIZE grid centered on CENTER_LAT/CENTER_LON."""
    date_str = date.strftime("%Y%m%d")
    output_path = PROCESSED_DIR / f"ppt_{date_str}.npy"
    if output_path.exists():
        return

    zip_path = download_prism_daily(date)

    with zipfile.ZipFile(zip_path, "r") as zf:
        tif_files = [n for n in zf.namelist() if n.lower().endswith((".tif", ".tiff"))]
        if not tif_files:
            raise ValueError(f"No GeoTIFF in {zip_path.name}: {zf.namelist()}")
        tif_data = zf.read(tif_files[0])

    with MemoryFile(tif_data) as memfile:
        with memfile.open() as src:
            x, y = transform("EPSG:4326", src.crs, [CENTER_LON], [CENTER_LAT])
            center_row, center_col = src.index(x[0], y[0])
            radius = GRID_SIZE // 2
            window = Window(center_col - radius, center_row - radius, GRID_SIZE, GRID_SIZE)

            grid = src.read(1, window=window, masked=True)
            if grid.shape != (GRID_SIZE, GRID_SIZE):
                raise ValueError(f"Unexpected grid shape for {date_str}: {grid.shape}")
            grid = grid.filled(np.nan).astype(np.float32)

            coords_path = PROCESSED_DIR / "grid_coordinates.npz"
            if not coords_path.exists():
                window_transform = src.window_transform(window)
                rows, cols = np.meshgrid(
                    np.arange(GRID_SIZE), np.arange(GRID_SIZE), indexing="ij"
                )
                xs, ys = xy(window_transform, rows, cols, offset="center")
                lons, lats = transform(
                    src.crs, "EPSG:4326",
                    np.array(xs).flatten().tolist(), np.array(ys).flatten().tolist(),
                )
                np.savez_compressed(
                    coords_path,
                    latitude=np.array(lats).reshape(GRID_SIZE, GRID_SIZE),
                    longitude=np.array(lons).reshape(GRID_SIZE, GRID_SIZE),
                )

    # Save atomically (temp name does not match the ppt_*.npy pattern)
    tmp_npy = PROCESSED_DIR / f"tmp_{date_str}.npy"
    np.save(tmp_npy, grid)
    tmp_npy.replace(output_path)

    if DELETE_ZIPS_AFTER_EXTRACT:
        zip_path.unlink(missing_ok=True)


def build_target_dates():
    days = pd.date_range(START_DATE, END_DATE, freq="D")
    if not WINTER_ONLY:
        return list(days)
    days = days[days.month.isin([12, 1, 2])]
    # December belongs to the following year's winter (Dec 2000 -> winter 2001)
    season = np.where(days.month == 12, days.year + 1, days.year)
    winters = list(np.unique(season))
    random.Random(SEED).shuffle(winters)
    return [d for w in winters for d in days[season == w]]


def main():
    for leftover in ZIP_DIR.glob("*.part"):
        leftover.unlink()

    target_dates = build_target_dates()
    already = sum((PROCESSED_DIR / f"ppt_{d.strftime('%Y%m%d')}.npy").exists() for d in target_dates)
    print(f"{len(target_dates)} target days, {already} already extracted, "
          f"{len(target_dates) - already} to go.")
    print(f"Data folder: {PROCESSED_DIR}")

    new, failures, consecutive = 0, [], 0
    pbar = tqdm(target_dates, desc="PRISM")
    try:
        for day in pbar:
            if (PROCESSED_DIR / f"ppt_{day.strftime('%Y%m%d')}.npy").exists():
                continue
            try:
                extract_prism_daily(day)
                new += 1
                consecutive = 0
            except Exception as error:
                failures.append((day, str(error)))
                consecutive += 1
                print(f"\nFailed {day.date()}: {error}")
                if consecutive >= MAX_CONSECUTIVE_FAILURES:
                    print("Too many consecutive failures; stopping. Rerun later to resume.")
                    break
                continue

            if new % 25 == 0:
                free = free_disk_gb(PROJECT_DIR)
                pbar.set_postfix(
                    new=new,
                    zips_mb=f"{folder_size_mb(ZIP_DIR, '*.zip'):.0f}",
                    npy_mb=f"{folder_size_mb(PROCESSED_DIR, 'ppt_*.npy'):.1f}",
                    free_gb=f"{free:.1f}",
                )
                if free < MIN_FREE_GB:
                    print(f"\nStopping: only {free:.1f} GB free.")
                    break
    except KeyboardInterrupt:
        print("\nInterrupted. Progress is saved; rerun to resume.")

    print(f"\nNewly processed: {new} | Failed: {len(failures)}")
    if failures:
        print("First failure:", failures[0][0].date(), failures[0][1])


if __name__ == "__main__":
    main()
