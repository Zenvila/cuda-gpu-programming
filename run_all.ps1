# Build and run all programs. Installs nothing.
Set-Location $PSScriptRoot
foreach ($tool in "nvcc", "cl") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Write-Host "$tool not found. Open 'Developer PowerShell for VS' and check CUDA Toolkit." -ForegroundColor Red
        exit 1
    }
}
New-Item -ItemType Directory -Force build | Out-Null
$programs = @(
    "01_vector_add\vector_add", "02_matrix_multiply\matrix_multiply",
    "03_reduction\reduction", "04_prefix_scan\prefix_scan", "05_histogram\histogram")
$failed = 0
foreach ($p in $programs) {
    $folder = Split-Path $p
    $name = Split-Path $p -Leaf
    Write-Host "`n=== $folder ==="
    nvcc -O2 "$p.cu" -o "build\$name.exe"
    if ($LASTEXITCODE -ne 0) { Write-Host "BUILD FAILED" -ForegroundColor Red; $failed++; continue }
    $out = & ".\build\$name.exe"
    if ($LASTEXITCODE -ne 0) { $failed++ }
    $out
    $out | Set-Content -Encoding ascii "$folder\output.txt"
}
Write-Host "`nFailed programs: $failed"
exit $failed
