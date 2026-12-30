# 03. Reduction (Parallel Sum)

## What it does
Adds 16 million numbers. Each block of 256 threads adds its part like a tree. The kernel repeats until one value is left.

**Roman Urdu:** 1.6 crore numbers jama hote hain. 256 threads ka har block tree ki tarah apna hissa jama karta hai, jab tak ek value na bach jaye.

## Why it is needed
Many threads cannot safely add into one variable at the same time, so we combine results step by step.

**Roman Urdu:** Bohat se threads ek variable mein ek saath safely jama nahi kar sakte, is liye step by step jorte hain.

## Where it is used
Loss and average in machine learning, max and min, statistics.

## Build and run (PowerShell, from repo root)
```powershell
mkdir build -Force
nvcc -O2 03_reduction\reduction.cu -o build\reduction.exe
.\build\reduction.exe
```

## Timing output
Not recorded yet. Run `run_all.ps1` to see the real numbers on your GPU.
