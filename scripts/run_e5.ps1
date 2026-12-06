# E5 (H4): performance cores vs. efficiency cores, run from WINDOWS (not WSL).
#
# Why Windows: WSL2 is a virtual machine, so its CPUs are not pinned to physical cores.
# Native Windows lets llama.cpp pin each thread to a chosen logical processor.
#
# What it does:
#   1. asks Windows which logical processors are P-cores and which are E-cores
#      (GetSystemCpuSetInformation -> EfficiencyClass), writes results\e5_cpusets.csv
#   2. downloads the official llama.cpp $Tag Windows CPU build (once) into third_party\
#   3. copies the model from WSL to a local Windows folder (mmap over \\wsl$ is slow)
#   4. runs llama-bench decode (tg128) and prefill (pp512) on each core set, threads
#      pinned with --cpu-mask/--cpu-strict      -> results\e5_cores.csv
#
# Usage (PowerShell, from the repo folder as seen from Windows, e.g.
#        cd \\wsl.localhost\Ubuntu\home\<you>\Memory-Wall-Reproduction):
#   powershell -ExecutionPolicy Bypass -File scripts\run_e5.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_e5.ps1 -Quick
# Plugged in, power mode "Best performance", other apps closed. ~10-15 min.
param(
  [string]$Model = "models\qwen2.5-1.5b-Q4_0.gguf",
  [string]$Tag = "b13024",
  [int]$Reps = 5,
  [switch]$Quick
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
New-Item -ItemType Directory -Force results | Out-Null
if ($Quick) { $Reps = 2 }

# ------------------------------------------------------------ 1. P/E core map
Add-Type -TypeDefinition @"
using System; using System.Runtime.InteropServices; using System.Collections.Generic;
public static class CpuSets {
  [DllImport("kernel32.dll", SetLastError=true)]
  static extern bool GetSystemCpuSetInformation(IntPtr info, uint len, out uint ret, IntPtr proc, uint flags);
  // returns rows of {logical processor index, core index, efficiency class}
  public static List<int[]> Get() {
    uint len; GetSystemCpuSetInformation(IntPtr.Zero, 0, out len, IntPtr.Zero, 0);
    IntPtr buf = Marshal.AllocHGlobal((int)len);
    var rows = new List<int[]>();
    try {
      if (!GetSystemCpuSetInformation(buf, len, out len, IntPtr.Zero, 0)) throw new Exception("GetSystemCpuSetInformation failed");
      int off = 0;
      while (off < len) {
        int size = Marshal.ReadInt32(buf, off);
        byte lp = Marshal.ReadByte(buf, off + 14), core = Marshal.ReadByte(buf, off + 15), eff = Marshal.ReadByte(buf, off + 18);
        rows.Add(new int[] { lp, core, eff });
        off += size;
      }
    } finally { Marshal.FreeHGlobal(buf); }
    return rows;
  }
}
"@
$sets = [CpuSets]::Get() | ForEach-Object { [pscustomobject]@{ lp = $_[0]; core = $_[1]; eff = $_[2] } }
$sets | Export-Csv -NoTypeInformation results\e5_cpusets.csv
$maxEff = ($sets | Measure-Object eff -Maximum).Maximum
$P = $sets | Where-Object { $_.eff -eq $maxEff }          # performance cores (higher class)
$E = $sets | Where-Object { $_.eff -ne $maxEff }          # efficiency cores
if (-not $E) { throw "No efficiency cores found: this CPU is not hybrid, H4 does not apply." }
$P1 = $P | Group-Object core | ForEach-Object { $_.Group[0] }   # one logical CPU per P-core
Write-Host ("P-core logical CPUs: " + (($P | ForEach-Object lp) -join ",") + "  (" + $P1.Count + " cores)")
Write-Host ("E-core logical CPUs: " + (($E | ForEach-Object lp) -join ","))

function Mask($rows) { $m = [uint64]0; foreach ($r in $rows) { $m = $m -bor ([uint64]1 -shl $r.lp) }; "0x{0:X}" -f $m }

# core sets: name, logical CPUs
$configs = @(
  @{ name = "P-cores (1 thread/core)"; rows = $P1 },
  @{ name = "P-cores (2 threads/core)"; rows = $P },
  @{ name = "E-cores (4)";             rows = ($E | Select-Object -First 4) },
  @{ name = "E-cores (all)";           rows = $E },
  @{ name = "P (1/core) + E";          rows = @($P1) + @($E) },
  @{ name = "All logical CPUs";        rows = $sets }
)

# ------------------------------------------------------------ 2. llama.cpp Windows build
$bin = "third_party\llama-win-$Tag"
$exe = Join-Path $bin "llama-bench.exe"
if (-not (Test-Path $exe)) {
  $zip = "third_party\llama-$Tag-win.zip"
  New-Item -ItemType Directory -Force third_party | Out-Null
  $url = "https://github.com/ggml-org/llama.cpp/releases/download/$Tag/llama-$Tag-bin-win-cpu-x64.zip"
  Write-Host "downloading $url"
  Invoke-WebRequest $url -OutFile $zip
  Expand-Archive $zip -DestinationPath $bin -Force
  $found = Get-ChildItem $bin -Recurse -Filter llama-bench.exe | Select-Object -First 1
  if ($found.DirectoryName -ne (Resolve-Path $bin).Path) { $exe = $found.FullName }
}
& $exe --version 2>&1 | Select-Object -First 2

# ------------------------------------------------------------ 3. model to a local disk
$local = Join-Path $env:USERPROFILE "memwall_models"
New-Item -ItemType Directory -Force $local | Out-Null
$localModel = Join-Path $local (Split-Path $Model -Leaf)
if (-not (Test-Path $localModel)) { Write-Host "copying $Model -> $localModel"; Copy-Item $Model $localModel }

# ------------------------------------------------------------ 4. runs
$out = "results\e5_cores.csv"
if (Test-Path $out) { Remove-Item $out }
$ngen = if ($Quick) { 32 } else { 128 }
$npp = if ($Quick) { 128 } else { 512 }
foreach ($c in $configs) {
  $n = @($c.rows).Count; $mask = Mask $c.rows
  Write-Host ("== {0}: {1} threads, mask {2}" -f $c.name, $n, $mask)
  foreach ($test in @(@("-p", "0", "-n", "$ngen"), @("-p", "$npp", "-n", "0"))) {
    $csv = & $exe -m $localModel -t $n -C $mask --cpu-strict 1 -r $Reps -o csv @test 2>$null
    $rows = $csv | ConvertFrom-Csv
    foreach ($r in $rows) {
      $r | Add-Member config $c.name; $r | Add-Member n_logical $n
      $kind = if ([int]$r.n_gen -gt 0) { "decode" } else { "prefill" }
      Write-Host ("   {0,-8} {1,8:N1} tok/s" -f $kind, [double]$r.avg_ts)
      $r | Export-Csv -NoTypeInformation -Append $out
    }
  }
}
Write-Host "== done: $out. Back in WSL: python3 analysis/llm_plot.py"
