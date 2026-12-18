# Crea (o recrea) el acceso directo de Susurro en el Escritorio. No arranca solo con Windows.
$app     = Join-Path $PSScriptRoot "susurro.py"
$pythonw = Join-Path $env:USERPROFILE ".venvs\susurro\Scripts\pythonw.exe"
$lnk = Join-Path ([Environment]::GetFolderPath('Desktop')) "Susurro.lnk"
$s = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk)
$s.TargetPath       = $pythonw
$s.Arguments        = "`"$app`""
$s.WorkingDirectory = $PSScriptRoot
$s.IconLocation     = (Join-Path $PSScriptRoot "susurro.ico")
$s.Description      = "Susurro: te sopla la respuesta en las reuniones"
$s.Save()
Write-Output "Acceso directo creado: $lnk"
