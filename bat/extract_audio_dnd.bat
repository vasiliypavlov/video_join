@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

:: Проверка перетаскивания файлов
if "%~1"=="" (
    echo [Инструкция] Перетащите один или несколько видеофайлов на иконку этого .bat-файла!
    pause
    exit /b
)

:: Выбор формата сохранения
echo Выберите формат извлечения звука:
echo [1] WAV ^(без сжатия, идеально для монтажа и нейросетей^)
echo [2] Оригинал без перекодирования ^(мгновенно, обычно .m4a или .opus^)
echo [3] MP3 ^(320 кбит/с, максимальное качество для плееров^)
echo.
set /p "MODE=Введите цифру (1, 2 или 3, по умолчанию 1): "

echo.

:loop
if "%~1"=="" goto done

set "INPUT_VIDEO=%~1"
set "BASE_PATH=%~dpn1"

echo Обработка: "%~nx1"
echo -----------------------------------------

if "%MODE%"=="2" (
    :: Определение родного кодека аудиодорожки через ffprobe
    set "CODEC="
    for /f "delims=" %%C in ('ffprobe -v error -select_streams a:0 -show_entries stream^=codec_name -of default^=noprint_wrappers^=1:nokey^=1 "%INPUT_VIDEO%"') do (
        set "CODEC=%%C"
    )

    if not defined CODEC (
        echo [Пропуск] В файле "%~nx1" нет аудиодорожки!
        goto next
    )

    :: Подбор правильного расширения контейнера под кодек
    set "EXT=mka"
    if "!CODEC!"=="aac" set "EXT=m4a"
    if "!CODEC!"=="mp3" set "EXT=mp3"
    if "!CODEC!"=="opus" set "EXT=opus"
    if "!CODEC!"=="vorbis" set "EXT=ogg"
    if "!CODEC!"=="flac" set "EXT=flac"
    if "!CODEC!"=="pcm_s16le" set "EXT=wav"

    ffmpeg -y -i "%INPUT_VIDEO%" -vn -c:a copy "!BASE_PATH!.!EXT!"
    echo Сохранено: "%~n1.!EXT!" ^(кодек: !CODEC!^)

) else if "%MODE%"=="3" (
    :: Конвертация в MP3 320 kbps
    ffmpeg -y -i "%INPUT_VIDEO%" -vn -c:a libmp3lame -b:a 320k "%BASE_PATH%.mp3"
    echo Сохранено: "%~n1.mp3"

) else (
    :: Конвертация в стандартный WAV (16-bit PCM, 44.1/48 kHz)
    ffmpeg -y -i "%INPUT_VIDEO%" -vn -c:a pcm_s16le "%BASE_PATH%.wav"
    echo Сохранено: "%~n1.wav"
)

echo -----------------------------------------
echo.

:next
shift
goto loop

:done
echo Все задачи выполнены!
pause
