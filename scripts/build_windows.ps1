<#
.SYNOPSIS
    Build blender-blood natively on Windows x86_64 (with optional CUDA PTX & Vulkan SPIR-V kernels).
.PARAMETER CudaArch
    CUDA SM architecture for nvcc PTX compilation (default: sm_86 for RTX 3070).
.PARAMETER SkipGpuKernels
    Skip optional nvcc/glslangValidator kernel compilation even if installed.
.PARAMETER Install
    Atomically copy built binary (and optional GPU kernels) to $InstallDir.
.PARAMETER InstallDir
    Target installation directory (default: $env:LOCALAPPDATA\blender-blood).
#>
param(
    [string]$CudaArch = "sm_86",
    [switch]$SkipGpuKernels,
    [switch]$Install,
    [string]$InstallDir = ""
)

$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BuildDir = Join-Path $Root "build"
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

# Locate Blood compiler
$BloodBin = if ($env:BLOOD_BIN) { $env:BLOOD_BIN } else { $null }
if (-not $BloodBin) {
    $Cmd = Get-Command "blood.exe" -ErrorAction SilentlyContinue
    if (-not $Cmd) { $Cmd = Get-Command "blood" -ErrorAction SilentlyContinue }
    if ($Cmd) {
        $BloodBin = $Cmd.Source
    } elseif (Test-Path (Join-Path $env:USERPROFILE ".blood\bin\blood.exe")) {
        $BloodBin = Join-Path $env:USERPROFILE ".blood\bin\blood.exe"
    } else {
        throw "Blood compiler not found on PATH (or %USERPROFILE%\.blood\bin\blood.exe). Set BLOOD_BIN."
    }
}

Push-Location $Root
try {
    Write-Host "==> Typechecking blender-blood..."
    & $BloodBin check
    if ($LASTEXITCODE -ne 0) { throw "blood check failed with exit code $LASTEXITCODE" }

    $OutExe = Join-Path $BuildDir "blender-blood.exe"
    if (-not $env:BLOOD_CPU) { $env:BLOOD_CPU = "native" }
    Write-Host "==> Building Windows x86_64 binary (--opt 3, BLOOD_CPU=$env:BLOOD_CPU)..."
    & $BloodBin build --opt 3 -o $OutExe
    if ($LASTEXITCODE -ne 0) { throw "blood build failed with exit code $LASTEXITCODE" }

    $BuiltPtx = $null
    $BuiltSpv = $null

    if (-not $SkipGpuKernels) {
        # Optional CUDA PTX kernel (zero runtime coupling; loaded via nvcuda.dll)
        $Nvcc = Get-Command "nvcc.exe" -ErrorAction SilentlyContinue
        if (-not $Nvcc) { $Nvcc = Get-Command "nvcc" -ErrorAction SilentlyContinue }
        if ($Nvcc) {
            $CuSrc = Join-Path $Root "c\kernels\pt_bvh.cu"
            $PtxOut = Join-Path $BuildDir "pt_bvh.ptx"
            Write-Host "==> Compiling optional CUDA PTX kernel ($CudaArch)..."
            & $Nvcc.Source -ptx -O3 "-arch=$CudaArch" $CuSrc -o $PtxOut
            if ($LASTEXITCODE -eq 0) {
                $BuiltPtx = $PtxOut
                Write-Host "    Built: $PtxOut"
            } else {
                Write-Warning "nvcc failed (exit $LASTEXITCODE); continuing with CPU multi-threaded backend."
            }
        } else {
            Write-Host "==> nvcc not found; skipping optional CUDA PTX kernel (multi-threaded Win32 CPU active)."
        }

        # Optional Vulkan SPIR-V kernel
        $Glslang = Get-Command "glslangValidator.exe" -ErrorAction SilentlyContinue
        if (-not $Glslang) { $Glslang = Get-Command "glslangValidator" -ErrorAction SilentlyContinue }
        if ($Glslang) {
            $CompSrc = Join-Path $Root "c\kernels\pt_bvh.comp"
            $SpvOut = Join-Path $BuildDir "pt_bvh.spv"
            Write-Host "==> Compiling optional Vulkan SPIR-V kernel..."
            & $Glslang.Source -V $CompSrc -o $SpvOut
            if ($LASTEXITCODE -eq 0) {
                $BuiltSpv = $SpvOut
                Write-Host "    Built: $SpvOut"
            } else {
                Write-Warning "glslangValidator failed (exit $LASTEXITCODE); continuing."
            }
        }
    }

    Write-Host "==> Built: $OutExe"
    & $OutExe --version
    & $OutExe gpu-info

    if ($Install) {
        if (-not $InstallDir) {
            $InstallDir = Join-Path $env:LOCALAPPDATA "blender-blood"
        }
        New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
        $TmpExe = Join-Path $InstallDir ".blender-blood.tmp.$PID.exe"
        $DstExe = Join-Path $InstallDir "blender-blood.exe"
        Copy-Item -Force $OutExe $TmpExe
        Move-Item -Force $TmpExe $DstExe
        Write-Host "==> Installed atomically: $DstExe"
        if ($BuiltPtx) {
            $TmpPtx = Join-Path $InstallDir ".pt_bvh.tmp.$PID.ptx"
            $DstPtx = Join-Path $InstallDir "pt_bvh.ptx"
            Copy-Item -Force $BuiltPtx $TmpPtx
            Move-Item -Force $TmpPtx $DstPtx
        }
        if ($BuiltSpv) {
            $TmpSpv = Join-Path $InstallDir ".pt_bvh.tmp.$PID.spv"
            $DstSpv = Join-Path $InstallDir "pt_bvh.spv"
            Copy-Item -Force $BuiltSpv $TmpSpv
            Move-Item -Force $TmpSpv $DstSpv
        }
    }
} finally {
    Pop-Location
}
