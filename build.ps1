param([string]$Python="python",[string]$Archive,[string]$Packages)
$name='LocalExplainableAIStudio'
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$dest=Join-Path $PWD 'dist'
if(Test-Path $dest){throw 'Use a clean build folder'}
New-Item -ItemType Directory $dest | Out-Null
function Get-VerifiedArchive($url,$hash,$folder){
 $tmp=[IO.Path]::GetTempFileName()+'.zip'
 if($Archive){Copy-Item $Archive $tmp}else{curl.exe -fsSL --retry 3 $url -o $tmp}
 if((Get-FileHash $tmp).Hash -ne $hash){throw 'Checksum mismatch'}
 Expand-Archive $tmp "$dest/$folder"
 Remove-Item -LiteralPath $tmp
}
Get-VerifiedArchive https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip 4ACBED6DD1C744B0376E3B1CF57CE906F9DC9E95E68824584C8099A63025A3C3 runtime
Add-Content "$dest/runtime/python312._pth" '..'
Copy-Item studio.py,base.py,index.html,LICENSE,NOTICE* $dest
go build -trimpath -o "$dest/$name.exe" launcher.go
if($LASTEXITCODE){throw 'Build failed'}

Copy-Item train.py,samples $dest -Recurse
Add-Content "$dest/runtime/python312._pth" 'Lib\site-packages'
if($Packages){robocopy $Packages "$dest/runtime/Lib/site-packages" /E /XD __pycache__ pip pip-*.dist-info /NFL /NDL; if($LASTEXITCODE -ge 8){throw "Copy failed"}}else{& $Python -m pip install --disable-pip-version-check --only-binary=:all: --no-compile --target "$dest/runtime/Lib/site-packages" -r requirements.txt
if($LASTEXITCODE){throw 'Package installation failed'}}
tar.exe -a -cf "$name-win-x64.zip" -C dist .
if($LASTEXITCODE){throw 'Archive failed'}
Get-FileHash "$name-win-x64.zip"

