# 02. Matrix Multiply

## What it does
Multiplies two 2048 x 2048 matrices twice: a naive kernel, then a tiled kernel. Tiled loads small 16 x 16 blocks into fast shared memory so threads can reuse them.

**Roman Urdu:** Do 2048 x 2048 matrices do tareeqon se multiply hoti hain. Tiled wala 16 x 16 ke tukre tez shared memory mein rakhta hai, taake threads unhein dobara use karein.

## Why it is needed
Global memory is slow. Reusing data in shared memory means fewer slow reads.

**Roman Urdu:** Global memory slow hai. Shared memory se data dobara use karne par slow reads kam hoti hain.

## Where it is used
Neural network layers, graphics, and scientific computing.

## Build and run (PowerShell, from repo root)
```powershell
mkdir build -Force
nvcc -O2 02_matrix_multiply\matrix_multiply.cu -o build\matrix_multiply.exe
.\build\matrix_multiply.exe
```

## Timing output
Not recorded yet. Run `run_all.ps1` to see the real numbers on your GPU.
