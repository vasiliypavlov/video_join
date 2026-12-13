# -*- coding: utf-8 -*-
"""Безопасный (offload / chunked) апскейл видео через SeedVR2 + чанковый RCAS sharpen.

Зачем нужна эта нода:
  1. Штатный SeedVR2VideoUpscaler (ComfyUI-SeedVR2_VideoUpscaler) держит все
     кадры ролика, декодированные батчи и буферы color_correction в памяти целиком
     между фазами -> на 10+ сек (240 кадров 1080x1920) упирается в 32 GB RAM.
  2. Штатный ImageSharpenKJ (rcas) переносит весь итоговый батч (240 x 1080p ~5.6 GiB)
     на GPU целиком (вход + выход ~11+ GiB VRAM) -> мгновенный OOM на карте 8 GB.

Что делает этот файл (не патчит сторонние пакеты):
  - SeedVR2VideoUpscalerOffload: режет входное видео на окна по chunk_size кадров
    (кратно batch_size) с перекрытием chunk_overlap, гоняет SeedVR2 по окнам,
    считает опциональный RCAS-sharpen прямо на маленьком чанке (batch=8), хранит
    накопленные кадры в uint8 (в 4 раза меньше RAM), сбрасывает кэш между окнами
    и автоматически сжимает chunk_size при CUDA OOM.
  - ImageSharpenChunked: отдельный чанковый RCAS для пайплайнов без SeedVR2
    (напр. CPU lanczos + GPU RCAS), обрабатывает батчами по 8 кадров без OOM.
"""
import gc
import importlib
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

try:
    import comfy.model_management as model_management
except Exception:  # вне ComfyUI
    model_management = None

try:
    import comfy.utils as comfy_utils
except Exception:  # вне ComfyUI
    comfy_utils = None


_STOCK_NODE_CLS = None


class _ProgressHelper:
    """Монотонный прогресс-бар для ComfyUI (/ws progress -> [кадры/всего] и ETA)."""

    def __init__(self, total):
        self.total = max(1, int(total))
        self.last = 0
        self._pbar = None
        if comfy_utils is not None and hasattr(comfy_utils, "ProgressBar"):
            try:
                self._pbar = comfy_utils.ProgressBar(self.total)
            except Exception:
                self._pbar = None

    def set(self, value):
        val = max(0, min(self.total, int(value)))
        if val <= self.last:
            return
        delta = val - self.last
        self.last = val
        if self._pbar is not None:
            try:
                if hasattr(self._pbar, "update_absolute"):
                    self._pbar.update_absolute(val, self.total)
                else:
                    self._pbar.update(delta)
            except Exception:
                pass


def _free_vram(collect_gc=False):
    if collect_gc:
        gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if model_management is not None:
        try:
            model_management.soft_empty_cache()
        except Exception:
            pass


def _unload_comfy_models():
    if model_management is not None:
        try:
            model_management.unload_all_models()
        except Exception:
            pass
    _free_vram(collect_gc=True)


def _is_oom_error(exc):
    msg = str(exc).lower()
    return ("out of memory" in msg) or ("cuda out of memory" in msg) or ("allocation on device" in msg)


def _custom_nodes_dirs():
    dirs = []
    try:
        import folder_paths

        base = getattr(folder_paths, "base_path", None)
        if base:
            dirs.append(os.path.join(base, "custom_nodes"))
        if hasattr(folder_paths, "get_folder_paths"):
            for p in folder_paths.get_folder_paths("custom_nodes") or []:
                dirs.append(p)
    except Exception:
        pass
    here_dir = os.path.dirname(os.path.abspath(__file__))
    dirs.append(here_dir)
    parent = os.path.dirname(here_dir)
    dirs.append(os.path.join(parent, "custom_nodes"))
    dirs.append(parent)
    out = []
    for d in dirs:
        if d and d not in out and os.path.isdir(d):
            out.append(d)
    return out


def _resolve_stock_seedvr2_cls():
    """Находит штатный класс SeedVR2VideoUpscaler из установленного ComfyUI-SeedVR2_VideoUpscaler."""
    global _STOCK_NODE_CLS
    if _STOCK_NODE_CLS is not None:
        return _STOCK_NODE_CLS

    try:
        import nodes as comfy_nodes

        mappings = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}) or {}
        cls = mappings.get("SeedVR2VideoUpscaler")
        if cls is not None:
            _STOCK_NODE_CLS = cls
            return cls
    except Exception:
        pass

    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        cls = getattr(mod, "SeedVR2VideoUpscaler", None)
        if cls is not None:
            _STOCK_NODE_CLS = cls
            return cls

    for d in _custom_nodes_dirs():
        try:
            entries = sorted(os.listdir(d))
        except OSError:
            continue
        for name in entries:
            if "seedvr2" not in name.lower():
                continue
            full = os.path.join(d, name)
            if not os.path.isdir(full):
                continue
            if d not in sys.path:
                sys.path.insert(0, d)
            try:
                mod = importlib.import_module(name)
                cls = getattr(mod, "SeedVR2VideoUpscaler", None)
                if cls is not None:
                    _STOCK_NODE_CLS = cls
                    return cls
                if hasattr(mod, "NODE_CLASS_MAPPINGS"):
                    cls = mod.NODE_CLASS_MAPPINGS.get("SeedVR2VideoUpscaler")
                    if cls is not None:
                        _STOCK_NODE_CLS = cls
                        return cls
            except Exception:
                continue

    raise RuntimeError(
        "Пакет ComfyUI-SeedVR2_VideoUpscaler (нода SeedVR2VideoUpscaler) не найден в custom_nodes. "
        "Установите его через ComfyUI Manager."
    )


def _unwrap_node_output(res):
    """Извлекает IMAGE-тензор из возврата V1 tuple или V3 NodeOutput."""
    if hasattr(res, "result"):
        res = res.result
    if isinstance(res, (tuple, list)):
        if not res:
            raise RuntimeError("SeedVR2VideoUpscaler вернул пустой результат")
        return res[0]
    return res


def _call_stock_seedvr2(stock_cls, **kwargs):
    """Вызывает штатную ноду SeedVR2VideoUpscaler (поддержка V1 instance-метода и V3 classmethod)."""
    fn_name = getattr(stock_cls, "FUNCTION", "execute")
    fn = getattr(stock_cls, fn_name, None)
    if fn is None:
        inst = stock_cls()
        fn = getattr(inst, fn_name)
        return _unwrap_node_output(fn(**kwargs))
    # Проверяем, нужен ли экземпляр (не classmethod и не staticmethod)
    try:
        out = fn(**kwargs)
    except TypeError:
        inst = stock_cls()
        out = getattr(inst, fn_name)(**kwargs)
    return _unwrap_node_output(out)


def _rcas_apply_tensor(batch_bhwc, strength):
    """FidelityFX-подобный RCAS (4-соседний адаптивный фильтр резкости) для (B, H, W, C) в [0, 1]."""
    if strength <= 1e-4:
        return batch_bhwc
    s = float(strength)
    x = batch_bhwc.permute(0, 3, 1, 2).float()  # (B, C, H, W)
    pad = F.pad(x, (1, 1, 1, 1), mode="replicate")
    n = pad[:, :, :-2, 1:-1]
    so = pad[:, :, 2:, 1:-1]
    w = pad[:, :, 1:-1, :-2]
    e = pad[:, :, 1:-1, 2:]
    c = x

    mn = torch.minimum(c, torch.minimum(torch.minimum(n, so), torch.minimum(w, e)))
    mx = torch.maximum(c, torch.maximum(torch.maximum(n, so), torch.maximum(w, e)))

    # Ограничитель: гасит усиление у краёв [0, 1] и на шумных пиках
    d_max = torch.clamp(1.0 - mx, min=0.0)
    lim = torch.minimum(mn, d_max)
    mx_safe = torch.clamp(mx, min=1e-5)

    # При s в [0, 1] пик в [-0.125 .. -0.20], при s > 1 усиливаем пропорционально
    peak = -0.125 - 0.075 * min(s, 1.0)
    if s > 1.0:
        peak *= s
    amp = torch.clamp(-lim / mx_safe, min=peak, max=0.0)
    if s < 1.0:
        amp = amp * s

    out = (c + amp * (n + so + w + e)) / (1.0 + 4.0 * amp)
    out = torch.clamp(out, 0.0, 1.0)
    return out.permute(0, 2, 3, 1)


def _rcas_sharpen_chunked(img_bhwc, strength, chunk_size=8, device=None):
    """Применяет RCAS батчами по chunk_size кадров (GPU с авто-fallback на CPU при OOM)."""
    if strength <= 1e-4 or img_bhwc.shape[0] == 0:
        return img_bhwc
    cs = max(1, int(chunk_size))
    if device is None:
        if model_management is not None:
            try:
                device = model_management.get_torch_device()
            except Exception:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_total = int(img_bhwc.shape[0])
    out_parts = []
    with torch.no_grad():
        for i in range(0, n_total, cs):
            sub = img_bhwc[i:min(n_total, i + cs)]
            res_cpu = None
            if getattr(device, "type", "cpu") != "cpu":
                try:
                    sub_gpu = sub.to(device=device, dtype=torch.float32)
                    res_gpu = _rcas_apply_tensor(sub_gpu, strength)
                    res_cpu = res_gpu.to(device="cpu", dtype=torch.float32)
                    del sub_gpu, res_gpu
                except (RuntimeError, getattr(torch.cuda, "OutOfMemoryError", RuntimeError)) as exc:
                    if not _is_oom_error(exc):
                        raise
                    _free_vram(collect_gc=True)
                    res_cpu = None
            if res_cpu is None:
                res_cpu = _rcas_apply_tensor(sub.cpu(), strength)
            out_parts.append(res_cpu)
    if len(out_parts) == 1:
        return out_parts[0]
    return torch.cat(out_parts, dim=0)


def _blend_ramp_u8(prev_u8, new_u8, t):
    """Плавное смешивание кадров перекрытия (uint8): t=0 -> prev, t=1 -> new."""
    p = prev_u8.astype(np.float32)
    n = new_u8.astype(np.float32)
    return np.clip(p * (1.0 - t) + n * t, 0.0, 255.0).astype(np.uint8)


class SeedVR2VideoUpscalerOffload:
    """Чанковый SeedVR2 апскейлер с overlap-блендингом, uint8-кэшем в RAM и встроенным RCAS."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "dit": ("SEEDVR2_DIT",),
                "vae": ("SEEDVR2_VAE",),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**32 - 1}),
                "resolution": ("INT", {"default": 1080, "min": 16, "max": 16384, "step": 2}),
                "max_resolution": ("INT", {"default": 1920, "min": 0, "max": 16384, "step": 2}),
                "batch_size": ("INT", {"default": 5, "min": 1, "max": 4096}),
                "uniform_batch_size": ("BOOLEAN", {"default": True}),
                "color_correction": (
                    ["lab", "wavelet", "wavelet_adaptive", "hsv", "adain", "none"],
                    {"default": "lab"},
                ),
            },
            "optional": {
                "temporal_overlap": ("INT", {"default": 1, "min": 0, "max": 16}),
                "prepend_frames": ("INT", {"default": 0, "min": 0, "max": 64}),
                "input_noise_scale": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "latent_noise_scale": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "offload_device": (["cpu", "none"], {"default": "cpu"}),
                "enable_debug": ("BOOLEAN", {"default": False}),
                "chunk_size": ("INT", {"default": 25, "min": 2, "max": 300}),
                "chunk_overlap": ("INT", {"default": 3, "min": 0, "max": 32}),
                "sharpen_strength": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 2.0, "step": 0.05}),
                "sharpen_batch": ("INT", {"default": 8, "min": 1, "max": 64}),
                "keep_ram_uint8": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("IMAGE",)
    FUNCTION = "upscale"
    CATEGORY = "SeedVR2"

    def upscale(
        self,
        image,
        dit,
        vae,
        seed=42,
        resolution=1080,
        max_resolution=1920,
        batch_size=5,
        uniform_batch_size=True,
        color_correction="lab",
        temporal_overlap=1,
        prepend_frames=0,
        input_noise_scale=0.0,
        latent_noise_scale=0.0,
        offload_device="cpu",
        enable_debug=False,
        chunk_size=25,
        chunk_overlap=3,
        sharpen_strength=0.20,
        sharpen_batch=8,
        keep_ram_uint8=True,
    ):
        stock_cls = _resolve_stock_seedvr2_cls()
        total_frames = int(image.shape[0])
        if total_frames < 1:
            raise RuntimeError("SeedVR2VideoUpscalerOffload: пустой вход (0 кадров)")

        _unload_comfy_models()
        pbar = _ProgressHelper(total_frames)

        c_size = max(2, min(int(chunk_size), total_frames)) if total_frames > 1 else 1
        c_ov = max(0, min(int(chunk_overlap), max(0, c_size - 1)))
        b_size = max(1, int(batch_size))

        print(
            "SeedVR2VideoUpscalerOffload: кадров=%d, chunk_size=%d, overlap=%d, "
            "batch_size=%d, res=%d (max %d), rcas=%.2f, ram=%s"
            % (
                total_frames,
                c_size,
                c_ov,
                b_size,
                int(resolution),
                int(max_resolution),
                float(sharpen_strength),
                "uint8" if keep_ram_uint8 else "float32",
            )
        )

        merged = []
        start = 0
        chunk_idx = 0
        out_hw = None

        while start < total_frames:
            if total_frames > 1 and (total_frames - start) < 2:
                start = max(0, total_frames - 2)
            ov = len(merged) - start
            eff_chunk = max(c_size, min(total_frames - start, ov + 1)) if ov > 0 else c_size
            end = min(total_frames, start + eff_chunk)
            eff_len = end - start
            eff_b = min(b_size, eff_len)
            eff_ov_t = min(int(temporal_overlap), max(0, eff_len - 1))
            eff_prep = int(prepend_frames) if start == 0 else 0

            chunk_in = image[start:end]
            chunk_raw = None
            chunk_sharp = None
            try:
                chunk_raw = _call_stock_seedvr2(
                    stock_cls,
                    image=chunk_in,
                    dit=dit,
                    vae=vae,
                    seed=int(seed),
                    resolution=int(resolution),
                    max_resolution=int(max_resolution),
                    batch_size=int(eff_b),
                    uniform_batch_size=bool(uniform_batch_size),
                    color_correction=color_correction,
                    temporal_overlap=int(eff_ov_t),
                    prepend_frames=int(eff_prep),
                    input_noise_scale=float(input_noise_scale),
                    latent_noise_scale=float(latent_noise_scale),
                    offload_device=offload_device,
                    enable_debug=bool(enable_debug),
                )
                if eff_prep > 0 and int(chunk_raw.shape[0]) > eff_len:
                    chunk_raw = chunk_raw[-eff_len:]

                if float(sharpen_strength) > 1e-4:
                    chunk_sharp = _rcas_sharpen_chunked(
                        chunk_raw, float(sharpen_strength), chunk_size=int(sharpen_batch)
                    )
                else:
                    chunk_sharp = chunk_raw
            except (RuntimeError, getattr(torch.cuda, "OutOfMemoryError", RuntimeError)) as exc:
                del chunk_in, chunk_raw, chunk_sharp
                _free_vram(collect_gc=True)
                if _is_oom_error(exc):
                    min_chunk = max(3, ov + 1) if ov > 0 else 3
                    if c_size > min_chunk:
                        c_size = max(min_chunk, c_size // 2)
                        c_ov = min(c_ov, max(0, c_size - 2))
                        print(
                            "SeedVR2VideoUpscalerOffload: нехватка памяти на чанке %d..%d -> "
                            "уменьшаю chunk_size=%d, overlap=%d и повторяю"
                            % (start, end - 1, c_size, c_ov)
                        )
                        continue
                    if b_size > 1:
                        b_size = max(1, b_size // 2)
                        print(
                            "SeedVR2VideoUpscalerOffload: нехватка памяти -> уменьшаю batch_size=%d и повторяю"
                            % b_size
                        )
                        continue
                raise

            # Если размер немного плавает на первом vs последующих чанках - приводим к размеру 1-го чанка
            if out_hw is None:
                out_hw = (int(chunk_sharp.shape[1]), int(chunk_sharp.shape[2]))
            elif (int(chunk_sharp.shape[1]), int(chunk_sharp.shape[2])) != out_hw:
                c_bchw = chunk_sharp.permute(0, 3, 1, 2).float()
                c_bchw = F.interpolate(c_bchw, size=out_hw, mode="bilinear", align_corners=False)
                chunk_sharp = c_bchw.permute(0, 2, 3, 1)

            if keep_ram_uint8:
                chunk_np = (
                    torch.clamp(chunk_sharp.detach().cpu().float(), 0.0, 1.0) * 255.0 + 0.5
                ).to(torch.uint8).numpy()
                frames_list = [chunk_np[k] for k in range(chunk_np.shape[0])]
            else:
                chunk_f32 = chunk_sharp.detach().cpu().float().numpy()
                frames_list = [chunk_f32[k] for k in range(chunk_f32.shape[0])]

            del chunk_in, chunk_raw, chunk_sharp
            _free_vram(collect_gc=True)

            n_ov = min(ov, len(frames_list)) if ov > 0 else 0
            if n_ov > 0:
                for j in range(n_ov):
                    t = (j + 1.0) / (ov + 1.0)
                    if keep_ram_uint8:
                        merged[start + j] = _blend_ramp_u8(merged[start + j], frames_list[j], t)
                    else:
                        merged[start + j] = np.clip(
                            merged[start + j] * (1.0 - t) + frames_list[j] * t, 0.0, 1.0
                        ).astype(np.float32)
                merged.extend(frames_list[n_ov:])
            else:
                merged.extend(frames_list)

            del frames_list
            chunk_idx += 1
            pbar.set(len(merged))
            print(
                "  чанк %d: кадры %d..%d, накоплено %d/%d"
                % (chunk_idx, start, end - 1, len(merged), total_frames)
            )
            if end >= total_frames:
                break
            next_start = len(merged) - c_ov
            if next_start <= start:
                next_start = start + 1
            start = next_start

        # Собираем итоговый tensor по одному кадру, освобождая список merged на лету (экономия RAM)
        n_out = len(merged)
        h_out, w_out = out_hw
        out_tensor = torch.empty((n_out, h_out, w_out, 3), dtype=torch.float32)
        for i in range(n_out):
            frm = merged[i]
            merged[i] = None
            t_frm = torch.from_numpy(frm)
            if keep_ram_uint8:
                out_tensor[i].copy_(t_frm.float() / 255.0)
            else:
                out_tensor[i].copy_(t_frm)
        del merged
        gc.collect()
        return (out_tensor,)


class ImageSharpenChunked:
    """Чанковый RCAS sharpen для IMAGE (не уходит в OOM на 8 GB VRAM при длинных роликах)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "strength": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
            "optional": {
                "chunk_size": ("INT", {"default": 8, "min": 1, "max": 128}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("IMAGE",)
    FUNCTION = "sharpen"
    CATEGORY = "image/postprocessing"

    def sharpen(self, image, strength=0.25, chunk_size=8):
        if float(strength) <= 1e-4:
            return (image,)
        res = _rcas_sharpen_chunked(image, float(strength), chunk_size=int(chunk_size))
        _free_vram(collect_gc=True)
        return (res,)


NODE_CLASS_MAPPINGS = {
    "SeedVR2VideoUpscalerOffload": SeedVR2VideoUpscalerOffload,
    "ImageSharpenChunked": ImageSharpenChunked,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SeedVR2VideoUpscalerOffload": "SeedVR2 Video Upscaler (offload / chunked)",
    "ImageSharpenChunked": "Image Sharpen RCAS (chunked)",
}
