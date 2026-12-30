# cuda-gpu-programming

Small, working CUDA programs for learning GPU programming. Each one checks its own result against the CPU and prints PASS or FAIL.

**Roman Urdu:** GPU programming seekhne ke liye chhote CUDA programs. Har program apna result CPU se check karta hai.

| Folder | Topic |
|---|---|
| [01_vector_add](01_vector_add) | First kernel, compared with CPU |
| [02_matrix_multiply](02_matrix_multiply) | Naive vs shared-memory tiled |
| [03_reduction](03_reduction) | Parallel sum |
| [04_prefix_scan](04_prefix_scan) | Inclusive and exclusive scan |
| [05_histogram](05_histogram) | Atomics and local histograms |

## Requirements
- NVIDIA GPU and driver
- CUDA Toolkit (`nvcc`)
- On Windows: Visual Studio C++ build tools (`cl.exe`)

## How to run
From "Developer PowerShell for VS", in the repo root:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

This builds every program into `build\`, runs it, and saves the output to `output.txt` in its folder.

## License
MIT, see [LICENSE](LICENSE).
