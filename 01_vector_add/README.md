# 01. Vector Add

## What it does
Adds two big arrays. Each GPU thread adds one element. The CPU does the same job for comparison.

**Roman Urdu:** Do bari arrays jama hoti hain. Har GPU thread ek element jama karta hai. CPU bhi yehi kaam karta hai taake compare ho sake.

## Why it is needed
This is the basic CUDA flow: allocate, copy to GPU, run a kernel, copy back. Copy time matters too.

**Roman Urdu:** Yeh CUDA ka basic flow hai: memory lo, GPU par copy karo, kernel chalao, wapas lao. Copy ka time bhi gina jata hai.

## Where it is used
Image processing, signal processing, and vector math inside neural networks.

## Build and run (PowerShell, from repo root)
```powershell
mkdir build -Force
nvcc -O2 01_vector_add\vector_add.cu -o build\vector_add.exe
.\build\vector_add.exe
```

## Timing output
Not recorded yet. Run `run_all.ps1` to see the real numbers on your GPU.
