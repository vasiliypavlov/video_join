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
echo Выберите режим чисто аппаратного шумоподавления (GPU OpenCL + NVENC):
echo [1] Легкий  (убирает легкое зерно и мерцание, максимум деталей)
echo [2] Средний (оптимальный баланс для нейросетей и темных сцен)
echo [3] Сильный (агрессивная чистка сильного шума)
echo.
set /p "MODE=Введите цифру (1, 2 или 3, по умолчанию 2): "

if "%MODE%"=="1" (
    set "NL_S=1.5"
    set "HQ_PAR=1.5:1.5:3:3"
    set "TAG=gpu_denoise_light"
) else if "%MODE%"=="3" (
    set "NL_S=4.5"
    set "HQ_PAR=4.0:3.0:6:6"
    set "TAG=gpu_denoise_strong"
) else (
    set "NL_S=2.8"
    set "HQ_PAR=2.5:2.0:4.5:4.5"
    set "TAG=gpu_denoise_med"
)

echo.

:loop
if "%~1"=="" goto done

set "INPUT_VIDEO=%~1"
set "OUT_VIDEO=%~dpn1_%TAG%.mp4"

echo Аппаратная обработка GPU: "%~nx1"
echo -----------------------------------------

:: Инициализация OpenCL -> загрузка кадра в видеопамять -> nlmeans_opencl -> выгрузка -> быстрый межкадровый hqdn3d -> кодирование NVENC
ffmpeg -y -init_hw_device opencl=gpu:0 -filter_hw_device gpu -i "%INPUT_VIDEO%" -vf "format=yuv420p,hwupload,nlmeans_opencl=s=%NL_S%:p=7:r=15,hwdownload,format=yuv420p,hqdn3d=%HQ_PAR%,pad=ceil(iw/2)*2:ceil(ih/2)*2" -c:v h264_nvenc -preset p6 -tune hq -rc vbr -cq 19 -b:v 0 -c:a copy "%OUT_VIDEO%"

echo -----------------------------------------
echo Сохранено: "%OUT_VIDEO%"
echo.

shift
goto loop

:done
echo Все файлы обработаны!
pause
