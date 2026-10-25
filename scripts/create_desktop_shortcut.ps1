# Cria (ou atualiza) um atalho "Cervix-VIA AI" na Area de Trabalho.
# Alvo: o .vbs (sobe a API numa janela visivel + o painel numa janela nativa
# sem console). Icone: assets\cervix_via_ai.ico
#
# Uso:  powershell -ExecutionPolicy Bypass -File scripts\create_desktop_shortcut.ps1

$ErrorActionPreference = 'Stop'
$proj    = Split-Path -Parent $PSScriptRoot
$vbs     = Join-Path $proj 'Cervix-VIA AI.vbs'
$icon    = Join-Path $proj 'assets\cervix_via_ai.ico'
$desktop = [Environment]::GetFolderPath('Desktop')
$lnk     = Join-Path $desktop 'Cervix-VIA AI.lnk'

if (-not (Test-Path $vbs))  { throw "Nao encontrei: $vbs" }
if (-not (Test-Path $icon)) { Write-Warning "Icone ausente ($icon). Rode: python scripts\make_icon.py" }

$sh = New-Object -ComObject WScript.Shell
$s  = $sh.CreateShortcut($lnk)
$s.TargetPath       = 'wscript.exe'
$s.Arguments        = '"' + $vbs + '"'
$s.WorkingDirectory = $proj
$s.WindowStyle      = 1
$s.Description      = 'Cervix-VIA AI - AI-assisted decision support for VIA cervical screening (AI + IoT + FHIR)'
if (Test-Path $icon) { $s.IconLocation = "$icon,0" }
$s.Save()

Write-Host "Atalho criado: $lnk"
