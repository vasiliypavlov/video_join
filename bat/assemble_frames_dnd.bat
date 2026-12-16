@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

:: Проверка, перетащили ли папку
if "%~1"=="" (
    echo [Инструкция] Перетащите папку с кадрами прямо на иконку этого .bat-файла!
    pause
    exit /b
)

:loop
if "%~1"=="" goto done

:: Убираем возможный слеш на конце пути папки
set "FOLDER=%~1"
if "%FOLDER:~-1%"=="\" set "FOLDER=%FOLDER:~0,-1%"

if not exist "%FOLDER%\" (
    echo [Ошибка] "%~nx1" не является папкой!
    goto next
)

:: 1. Поиск первого файла (jpg или png) в папке
set "FIRST_FILE="
for /f "delims=" %%F in ('dir /b /on "%FOLDER%\*.jpg" "%FOLDER%\*.png" 2^>nul') do (
    if not defined FIRST_FILE set "FIRST_FILE=%%F"
)

if not defined FIRST_FILE (
    echo [Ошибка] В папке "%~nx1" не найдены кадры .jpg или .png!
    goto next
)

:: 2. Разбор имени файла (шаблоны frame_00001.jpg или ComfyUI_temp_XXXXX_00001_.png)
set "EXT=%FIRST_FILE:~-4%"
set "NAME_NO_EXT=%FIRST_FILE:~0,-4%"
set "SUFFIX="

:: Проверка на нижнее подчеркивание перед расширением (особенность ComfyUI)
if "%NAME_NO_EXT:~-1%"=="_" (
    set "SUFFIX=_"
    set "NAME_NO_EXT=!NAME_NO_EXT:~0,-1!"
)

:: Выделяем последние 5 символов как стартовый номер, остальное — префикс
set "NUM_STR=%NAME_NO_EXT:~-5%"
set "PREFIX=%NAME_NO_EXT:~0,-5%"

:: Перевод номера с нулями в целое число (через 100000 для защиты от восьмеричной системы)
set /a "START_NUM=1%NUM_STR% - 100000"

:: 3. Поиск исходного видео рядом с папкой (убираем суффикс _frames из имени папки)
set "FOLDER_NAME=%~nx1"
set "BASE_NAME=%FOLDER_NAME:_frames=%"
set "PARENT_DIR=%~dp1"
set "SOURCE_VIDEO="

for %%E in (mp4 mov mkv avi webm) do (
    if exist "%PARENT_DIR%%BASE_NAME%.%%E" (
        if not defined SOURCE_VIDEO set "SOURCE_VIDEO=%PARENT_DIR%%BASE_NAME%.%%E"
    )
)

:: Определение FPS и параметров аудио
set "FPS=24"
set "AUDIO_IN="
set "AUDIO_MAP="

if defined SOURCE_VIDEO (
    for /f "delims=" %%R in ('ffprobe -v error -select_streams v:0 -show_entries stream^=r_frame_rate -of default^=noprint_wrappers^=1:nokey^=1 "%SOURCE_VIDEO%"') do (
        set "FPS=%%R"
    )
    set "AUDIO_IN=-i "%SOURCE_VIDEO%""
    set "AUDIO_MAP=-map 0:v -map 1:a? -c:a copy -shortest"
)

set "OUT_VIDEO=%PARENT_DIR%%BASE_NAME%_rendered.mp4"

echo Папка:          "%FOLDER_NAME%"
echo Шаблон:         "%PREFIX%%%05d%SUFFIX%%EXT%"
echo Старт с кадра:  %START_NUM%
echo FPS:            %FPS%
if defined SOURCE_VIDEO (
    echo Звук и FPS из:  "%~nx1" ^(исходник найден^)
) else (
    echo Звук:           Нет ^(исходник рядом не найден, взят стандартный FPS 24^)
)
echo -----------------------------------------

:: 4. Сборка видео
ffmpeg -y -framerate %FPS% -start_number %START_NUM% -i "%FOLDER%\%PREFIX%%%05d%SUFFIX%%EXT%" %AUDIO_IN% -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" -c:v libx264 -pix_fmt yuv420p -crf 18 %AUDIO_MAP% "%OUT_VIDEO%"

echo -----------------------------------------
echo Сохранено: "%OUT_VIDEO%"
echo.

:next
shift
goto loop

:done
echo Все задачи выполнены!
pause
