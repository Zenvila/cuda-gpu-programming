# 04. Prefix Scan

## What it does
For input `3 1 4 2`, inclusive scan gives `3 4 8 10` and exclusive scan gives `0 3 4 8`. Blocks scan their own part, then block totals are scanned and added back.

**Roman Urdu:** Har position par ab tak ka total milta hai. Inclusive mein current element shamil hota hai, exclusive mein nahi. Pehle har block apna scan karta hai, phir pichle blocks ka total jora jata hai.

## Why it is needed
It looks sequential, but this method lets thousands of threads work together.

**Roman Urdu:** Yeh kaam line se hone wala lagta hai, lekin is tareeqe se hazaron threads mil kar karte hain.

## Where it is used
Stream compaction, radix sort, sparse matrices.

## Build and run (PowerShell, from repo root)
```powershell
mkdir build -Force
nvcc -O2 04_prefix_scan\prefix_scan.cu -o build\prefix_scan.exe
.\build\prefix_scan.exe
```

## Timing output
Not recorded yet. Run `run_all.ps1` to see the real numbers on your GPU.
