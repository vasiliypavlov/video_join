@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

:: Проверка перетаскивания файла
if "%~1"=="" (
    echo [Инструкция] Перетащите видеофайл на иконку этого .bat-файла!
    pause
    exit /b
)

set "INPUT_VIDEO=%~1"
set "BASE_PATH=%~dpn1"
set "EXT=%~x1"

echo Выбран файл: "%~nx1"
echo.
echo Введите одну или несколько точек разрезания ЧЕРЕЗ ПРОБЕЛ.
echo Примеры ввода:
echo   00:15 00:42 01:10
echo   5.5 12.0 25
echo.
set /p "POINTS=Точки разрезания: "

if "%POINTS%"=="" (
    echo [Ошибка] Точки разрезания не введены!
    pause
    exit /b
)

echo.
echo Выбор режима нарезки:
echo [1] Мгновенно без перекодирования ^(по ближайшим ключевым кадрам, 100%% оригинал^)
echo [2] Точно до кадра ^(с быстрым перекодированием через NVIDIA NVENC^)
echo.
set /p "MODE=Выберите режим (1 или 2, по умолчанию 1): "

echo.
echo Начинаем нарезку...
echo -----------------------------------------

set "START=0"
set /a "COUNT=1"

:: Проход по всем введенным точкам разрезания
for %%T in (%POINTS%) do (
    set "END=%%T"
    set "NUM=00!COUNT!"
    set "NUM=!NUM:~-2!"
    set "OUT_FILE=%BASE_PATH%_part!NUM!%EXT%"

    echo [Часть !NUM!] от !START! до !END! ...

    if "%MODE%"=="2" (
        ffmpeg -y -ss "!START!" -to "!END!" -i "%INPUT_VIDEO%" -c:v h264_nvenc -preset p6 -tune hq -rc vbr -cq 18 -b:v 0 -c:a aac -b:a 192k "!OUT_FILE!" >nul 2>&1
    ) else (
        ffmpeg -y -ss "!START!" -to "!END!" -i "%INPUT_VIDEO%" -c copy -avoid_negative_ts make_zero "!OUT_FILE!" >nul 2>&1
    )

    set "START=!END!"
    set /a "COUNT+=1"
)

:: Сохранение финального куска (от последней точки до конца видео)
set "NUM=00!COUNT!"
set "NUM=!NUM:~-2!"
set "OUT_FILE=%BASE_PATH%_part!NUM!%EXT%"

echo [Часть !NUM!] от !START! до конца видео ...

if "%MODE%"=="2" (
    ffmpeg -y -ss "!START!" -i "%INPUT_VIDEO%" -c:v h264_nvenc -preset p6 -tune hq -rc vbr -cq 18 -b:v 0 -c:a aac -b:a 192k "!OUT_FILE!" >nul 2>&1
) else (
    ffmpeg -y -ss "!START!" -i "%INPUT_VIDEO%" -c copy -avoid_negative_ts make_zero "!OUT_FILE!" >nul 2>&1
)

echo -----------------------------------------
echo Готово! Видео разрезано на !COUNT! частей.
pause
