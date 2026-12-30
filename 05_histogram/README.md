# 05. Histogram with Atomics

## What it does
Counts how often each byte value appears. Version 1 uses atomics on global bins. Version 2 counts in shared memory per block, then merges.

**Roman Urdu:** Ginta hai ke har value kitni baar aayi. Pehla tareeqa global bins par atomic use karta hai. Doosra har block mein shared memory mein ginta hai, phir jorta hai.

## Why it is needed
Atomics stop two threads from overwriting each other. Local counting reduces the waiting on global memory.

**Roman Urdu:** Atomic do threads ko ek doosre ka kaam overwrite karne se rokta hai. Local counting se global memory par intezar kam hota hai.

## Where it is used
Image brightness analysis, data analytics, feature binning in machine learning.

## Build and run (PowerShell, from repo root)
```powershell
mkdir build -Force
nvcc -O2 05_histogram\histogram.cu -o build\histogram.exe
.\build\histogram.exe
```

## Timing output
Not recorded yet. Run `run_all.ps1` to see the real numbers on your GPU.
