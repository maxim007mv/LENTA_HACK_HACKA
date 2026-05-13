$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath 'c:\Users\Maxim\Desktop\Институт\HACK'
$env:FFMPEG_BIN = 'C:\Users\Maxim\AppData\Roaming\Python\Python312\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe'
$env:APP_ADDR = '127.0.0.1:8080'
$env:WORKER_COUNT = '1'
$env:ML_HTTP_TIMEOUT = '300s'
$env:ML_RETRY_COUNT = '3'
$env:ML_RETRY_DELAY = '2s'
.\lenta-orchestrator.exe
