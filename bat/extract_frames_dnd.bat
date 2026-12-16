@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

:: Проверка, перетащили ли файл на скрипт
if "%~1"=="" (
    echo [Инструкция] Перетащите один или несколько видеофайлов прямо на иконку этого .bat-файла!
    pause
    exit /b
)

:: Цикл обработки всех перетащенных файлов
:loop
if "%~1"=="" goto done

set "INPUT_VIDEO=%~1"
:: Имя папки = путь до видео + имя видео без расширения
set "OUT_DIR=%~dpn1_frames"

echo Обработка: "%~nx1"
echo Папка вывода: "%OUT_DIR%"
echo -----------------------------------------

if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"

ffmpeg -i "%INPUT_VIDEO%" -fps_mode passthrough -qscale:v 1 -qmin 1 -qmax 1 "%OUT_DIR%\frame_%%05d.jpg"

echo -----------------------------------------
echo Готово для "%~nx1"!
echo.

:: Переход к следующему перетащенному файлу
shift
goto loop

:done
echo Все задачи выполнены!
pause
