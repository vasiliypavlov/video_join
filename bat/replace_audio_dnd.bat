@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

:: Проверка, что перетащено ровно два файла
if "%~2"=="" (
    echo [Инструкция] Выделите ОДНОВРЕМЕННО два файла ^(видео и аудио^) и перетащите их на этот .bat-файл!
    pause
    exit /b
)
if not "%~3"=="" (
    echo [Ошибка] Перетащено больше двух файлов! Выделите только одно видео и один аудиофайл.
    pause
    exit /b
)

set "VIDEO_FILE="
set "AUDIO_FILE="

:: Автоматическое определение, какой файл является видео, а какой — аудио
for %%F in ("%~1" "%~2") do (
    set "EXT=%%~xF"
    for %%V in (.mp4 .mov .mkv .avi .webm .flv .wmv .m4v) do (
        if /i "!EXT!"=="%%V" set "VIDEO_FILE=%%~F"
    )
    for %%A in (.wav .mp3 .m4a .aac .opus .ogg .flac .wma) do (
        if /i "!EXT!"=="%%A" set "AUDIO_FILE=%%~F"
    )
)

if not defined VIDEO_FILE (
    echo [Ошибка] Среди перетащенных файлов не найден видеофайл!
    pause
    exit /b
)
if not defined AUDIO_FILE (
    echo [Ошибка] Среди перетащенных файлов не найден аудиофайл!
    pause
    exit /b
)

for %%V in ("%VIDEO_FILE%") do (
    set "OUT_FILE=%%~dpnV_newaudio%%~xV"
    set "VIDEO_NAME=%%~nxV"
    set "VIDEO_EXT=%%~xV"
)
for %%A in ("%AUDIO_FILE%") do (
    set "AUDIO_NAME=%%~nxA"
)

echo Видео: "%VIDEO_NAME%"
echo Звук:  "%AUDIO_NAME%"
echo.
echo Выберите поведение при разной длительности видео и звука:
echo [1] Обрезать по длине видео ^(если звук длиннее — отрежется; если короче — останется как есть^)
echo [2] Обрезать по самому короткому файлу ^(-shortest^)
echo.
set /p "LEN_MODE=Введите цифру (1 или 2, по умолчанию 1): "

set "SHORT_FLAG="
if "%LEN_MODE%"=="2" set "SHORT_FLAG=-shortest"

echo.
echo Склеиваем потоки...
echo -----------------------------------------

:: Для WebM кодируем звук в Opus, для MP4/MOV/MKV — в AAC 256 кбит/с (видео не перекодируется!)
if /i "%VIDEO_EXT%"==".webm" (
    ffmpeg -y -i "%VIDEO_FILE%" -i "%AUDIO_FILE%" -map 0:v:0 -map 1:a:0 -c:v copy -c:a libopus -b:a 192k %SHORT_FLAG% "%OUT_FILE%"
) else (
    ffmpeg -y -i "%VIDEO_FILE%" -i "%AUDIO_FILE%" -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 256k %SHORT_FLAG% "%OUT_FILE%"
)

echo -----------------------------------------
echo Готово! Результат сохранен:
echo "%OUT_FILE%"
pause
