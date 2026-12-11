# -*- coding: utf-8 -*-
# 后台启动 / 停止显卡负载（隐藏窗口，纯后台运行）
param(
    [double]$Duty = 0.9,
    [int]$Cpu = 0,
    [int]$Iters = 20000,
    [double]$Seconds = 0,
    [switch]$Stop,
    [switch]$Status
)

$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot

# 自动定位 python.exe：优先 PATH，其次常见安装位置
function Find-Python {
    $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe'),
        (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'),
        (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe'),
        (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python310\python.exe'),
        'C:\Python313\python.exe',
        'C:\Python312\python.exe',
        'C:\Python311\python.exe'
    )
    foreach ($c in $candidates) {
        if ($c -and (Test-Path -LiteralPath $c)) { return $c }
    }
    return $null
}

$script = Join-Path $here 'gpu_load.py'
$pidFile = Join-Path $here 'gpu-load.pid'
$outLog  = Join-Path $here 'gpu-load.log'
$errLog  = Join-Path $here 'gpu-load.err.log'

function Get-Running {
    if (-not (Test-Path -LiteralPath $pidFile)) { return $null }
    $id = (Get-Content -LiteralPath $pidFile -First 1).Trim()
    if (-not $id) { return $null }
    $p = Get-Process -Id $id -ErrorAction SilentlyContinue
    if (-not $p) { return $null }
    return $p
}

if ($Stop) {
    $p = Get-Running
    if ($p) { Stop-Process -Id $p.Id -Force; Write-Host "已停止进程 PID=$($p.Id)" }
    else { Write-Host '没有在跑的负载进程。' }
    Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue
    return
}

if ($Status) {
    $p = Get-Running
    if ($p) { Write-Host "运行中 PID=$($p.Id)  已运行 $([int]((Get-Date)-$p.StartTime).TotalSeconds) 秒" }
    else { Write-Host '未运行。' }
    $smi = Join-Path $env:WINDIR 'System32\nvidia-smi.exe'
    & $smi --query-gpu=utilization.gpu,temperature.gpu,fan.speed,power.draw --format=csv
    return
}

# 已有实例就不重复启动
$existing = Get-Running
if ($existing) {
    Write-Host "已经在后台运行：PID=$($existing.Id)。如需换参数，先运行 .\Start-GpuLoad.ps1 -Stop"
    return
}

if (-not (Test-Path -LiteralPath $script)) { throw "找不到 gpu_load.py：$script" }
$py = Find-Python
if (-not $py) { throw '找不到 python.exe。请安装 Python 3（安装时勾选 Add to PATH），或把 python.exe 所在目录加入 PATH。' }
Write-Host "使用 Python: $py"

$argList = @('-u', $script, '--duty', $Duty, '--iters', $Iters, '--cpu', $Cpu)
if ($Seconds -gt 0) { $argList += '--seconds', $Seconds }

$env:PYTHONIOENCODING = 'utf-8'

# 启动前清空旧日志，避免历史残留造成乱码
if (Test-Path -LiteralPath $outLog) {
    try { [System.IO.File]::WriteAllText($outLog, '') } catch { }
}
if (Test-Path -LiteralPath $errLog) {
    try { [System.IO.File]::WriteAllText($errLog, '') } catch { }
}

$proc = Start-Process -FilePath $py -ArgumentList $argList -WorkingDirectory $here `
        -WindowStyle Hidden -RedirectStandardOutput $outLog -RedirectStandardError $errLog `
        -PassThru

$proc.Id | Set-Content -LiteralPath $pidFile -Encoding ASCII

Write-Host "已在后台启动：PID=$($proc.Id)  目标 $([int]($Duty*100))%  日志：$outLog"
Start-Sleep -Seconds 6

if ($proc.HasExited) {
    Write-Host '启动后立即退出了，错误信息：'
    Get-Content -LiteralPath $errLog -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue
    return
}

Write-Host '前 6 秒日志：'
Get-Content -LiteralPath $outLog -ErrorAction SilentlyContinue | Select-Object -Last 6
