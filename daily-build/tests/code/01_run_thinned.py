#!/usr/bin/env python
"""01_run_thinned.py - Phase 0: run the v1 detector, unmodified, on the
revisit-thinned CCI stack.  Only the input directory and the output
directory differ from the v1 CONUS run (run_detector.py is imported and
its CCI_DIR / RESULTS globals are redirected; detector_daily is used
verbatim).  Output tag: 'thin'.  Tile-checkpointed and resumable.

Usage: python 01_run_thinned.py R_LO R_HI   (window row range)
"""
import os, sys, time

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.dirname(TESTS)
CODE = os.path.join(BUILD, "code")
sys.path.insert(0, CODE)

import run_detector as rd

rd.CCI_DIR = os.path.join(TESTS, "data", "cci_thinned")
rd.RESULTS = os.path.join(TESTS, "results_thinned")
os.makedirs(rd.RESULTS, exist_ok=True)


def main():
    r_lo, r_hi = int(sys.argv[1]), int(sys.argv[2])
    tiles = []
    for r0 in range(r_lo, r_hi, 12):
        for c0 in range(0, rd.NLON, 12):
            tiles.append((r0, min(r0 + 12, rd.NLAT),
                          c0, min(c0 + 12, rd.NLON)))
    print(f"{len(tiles)} tiles, rows {r_lo}-{r_hi}", flush=True)
    for (r0, r1, c0, c1) in tiles:
        done = os.path.join(rd.RESULTS,
                            f"pixel_seasons_thin_r{r0:03d}_c{c0:03d}.parquet")
        if os.path.exists(done):
            print(f"tile r{r0} c{c0}: exists, skip", flush=True)
            continue
        t0 = time.time()
        nps, ntr = rd.run_tile(r0, r1, c0, c1, tag="thin")
        print(f"tile r{r0} c{c0}: {nps} pixel-seasons, {ntr} "
              f"transitions, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
