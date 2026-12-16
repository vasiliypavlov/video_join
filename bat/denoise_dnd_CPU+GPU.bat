@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

:: Проверка перетаскивания файлов
if "%~1"=="" (
    echo [Инструкция] Перетащите один или несколько видеофайлов на иконку этого .bat-файла!
    pause
    exit /b
)

:: Выбор пресета силы шумоподавления
echo Выберите режим шумоподавления:
echo [1] Легкий  (сохраняет максимум текстур, убирает легкое зерно и мерцание)
echo [2] Средний (оптимальный баланс для нейросетей и съемки в темноте)
echo [3] Сильный (для сильного шума и артефактов сжатия)
echo.
set /p "MODE=Введите цифру (1, 2 или 3, по умолчанию 2): "

if "%MODE%"=="1" (
    set "FILTER=nlmeans=s=1.5:p=7:r=15,hqdn3d=1.5:1.5:3:3"
    set "TAG=denoise_light"
) else if "%MODE%"=="3" (
    set "FILTER=nlmeans=s=4.5:p=7:r=15,hqdn3d=4.0:3.0:6:6"
    set "TAG=denoise_strong"
) else (
    set "FILTER=nlmeans=s=2.8:p=7:r=15,hqdn3d=2.5:2.0:4.5:4.5"
    set "TAG=denoise_med"
)

echo.

:loop
if "%~1"=="" goto done

set "INPUT_VIDEO=%~1"
set "OUT_VIDEO=%~dpn1_%TAG%.mp4"

echo Обработка (NVENC): "%~nx1"
echo Фильтры:           %FILTER%
echo -----------------------------------------

:: Запуск цепочки шумоподавления с аппаратным кодированием NVIDIA
ffmpeg -y -i "%INPUT_VIDEO%" -vf "%FILTER%,pad=ceil(iw/2)*2:ceil(ih/2)*2" -c:v h264_nvenc -preset p6 -tune hq -rc vbr -cq 19 -b:v 0 -pix_fmt yuv420p -c:a copy "%OUT_VIDEO%"

echo -----------------------------------------
echo Сохранено: "%OUT_VIDEO%"
echo.

shift
goto loop

:done
echo Все файлы обработаны!
pause
