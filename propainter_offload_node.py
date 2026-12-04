# -*- coding: utf-8 -*-
"""ProPainter Outpainting с offload-режимом (чанковая обработка + выгрузка моделей).

Зачем нужен этот режим. Штатная нода ProPainterOutpaint (daniabib/ComfyUI_ProPainter_Nodes)
держит в VRAM одновременно весь ролик: кадры, прямой и обратный оптический поток,
предсказанный поток, обновленные кадры и маски. На 124 кадрах 720x1304 это ~10 ГБ
одних только тензоров плюс пирамида корреляций RAFT - OOM на картах 8-12 ГБ.

Что делает эта нода:

  offload_mode = "chunked"      ролик режется на чанки по chunk_size кадров,
                                 между чанками VRAM освобождается, перехлест
                                 chunk_overlap кадров смешивается плавным рампом
  offload_mode = "chunked+park" то же + модели уезжают в RAM между чанками
  offload_mode = "off"          поведение штатной ноды (для сравнения)
  offload_mode = "cpu"          весь расчет на CPU, VRAM не нужен (очень долго)
  flow_scale   < 1.0            оптический поток считается на уменьшенной копии
                                 и растягивается обратно: главный выигрыш в VRAM
  model_cache  = True           модели грузятся один раз, а не на каждый вызов

Сторонний пакет не патчится: нода находит его по файлу propainter_nodes.py
в custom_nodes и использует его функции как есть.
"""
import gc
import importlib
import os
import sys
import types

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


_PACK = None
_MODEL_CACHE = {}
_ORIG_DEFORM_CONV2D = None
_SAFE_DEFORM_CONV2D = None
_DEFORM_CONV_CPU_FALLBACK = False
_DEFORM_CONV_WARNED = False


def _install_deform_conv_fallback():
    """Оборачивает torchvision.ops.deform_conv2d на случай torchvision без CUDA-ядра.

    На части Windows-сборок ComfyUI torchvision собран только с CPU-ядром
    torchvision::deform_conv2d (NotImplementedError на CUDA). Обертка сначала
    пробует штатный вызов (CUDA), а при NotImplementedError переносит только этот
    шаг (1/4 разрешения) на CPU в float32 и возвращает результат обратно на CUDA.
    """
    global _ORIG_DEFORM_CONV2D, _SAFE_DEFORM_CONV2D
    try:
        import torchvision.ops as tv_ops
        import torchvision.ops.deform_conv as tv_deform_conv
    except Exception:
        return

    if _SAFE_DEFORM_CONV2D is None:
        orig_fn = getattr(tv_ops, "deform_conv2d", None)
        if orig_fn is None:
            return
        _ORIG_DEFORM_CONV2D = orig_fn

        def _safe_deform_conv2d(
            input,
            offset,
            weight,
            bias=None,
            stride=(1, 1),
            padding=(0, 0),
            dilation=(1, 1),
            mask=None,
        ):
            global _DEFORM_CONV_CPU_FALLBACK, _DEFORM_CONV_WARNED
            if not _DEFORM_CONV_CPU_FALLBACK:
                try:
                    return orig_fn(
                        input,
                        offset,
                        weight,
                        bias=bias,
                        stride=stride,
                        padding=padding,
                        dilation=dilation,
                        mask=mask,
                    )
                except NotImplementedError as exc:
                    msg = str(exc)
                    if "deform_conv2d" not in msg and "CUDA" not in msg:
                        raise
                    _DEFORM_CONV_CPU_FALLBACK = True
                    if not _DEFORM_CONV_WARNED:
                        _DEFORM_CONV_WARNED = True
                        print(
                            "ProPainterOutpaintOffload: torchvision::deform_conv2d без CUDA — "
                            "включен автоматический CPU-fallback"
                        )

            dev = getattr(input, "device", None)
            out_dtype = getattr(input, "dtype", None)
            half_types = tuple(
                dt for dt in (getattr(torch, "float16", None), getattr(torch, "bfloat16", None))
                if dt is not None
            )
            if (
                dev is not None
                and getattr(dev, "type", "cpu") == "cpu"
                and out_dtype not in half_types
            ):
                return orig_fn(
                    input,
                    offset,
                    weight,
                    bias=bias,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    mask=mask,
                )

            cpu_dtype = getattr(torch, "float32", out_dtype) if out_dtype in half_types else out_dtype

            def _to_cpu(t):
                if t is None:
                    return None
                if hasattr(t, "detach"):
                    t = t.detach()
                return t.to(device="cpu", dtype=cpu_dtype)

            res = orig_fn(
                _to_cpu(input),
                _to_cpu(offset),
                _to_cpu(weight),
                bias=_to_cpu(bias),
                stride=stride,
                padding=padding,
                dilation=dilation,
                mask=_to_cpu(mask),
            )
            return res.to(device=dev, dtype=out_dtype)

        _safe_deform_conv2d._video_join_wrapped = True
        _SAFE_DEFORM_CONV2D = _safe_deform_conv2d

    tv_ops.deform_conv2d = _SAFE_DEFORM_CONV2D
    tv_deform_conv.deform_conv2d = _SAFE_DEFORM_CONV2D

    # На случай если пакет уже успел сделать `from torchvision.ops import deform_conv2d`
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        mod_name = getattr(mod, "__name__", "") or ""
        if "propainter" not in mod_name.lower() and "deform" not in mod_name.lower():
            continue
        try:
            if getattr(mod, "deform_conv2d", None) is _ORIG_DEFORM_CONV2D:
                setattr(mod, "deform_conv2d", _SAFE_DEFORM_CONV2D)
        except Exception:
            pass


_install_deform_conv_fallback()


# --------------------------------------------------------------- поиск пака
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


def _find_propainter_pack():
    """Ищет установленный ComfyUI_ProPainter_Nodes по файлу propainter_nodes.py.

    Возвращает (каталог пака, имя пака, каталог custom_nodes).
    """
    for d in _custom_nodes_dirs():
        try:
            entries = sorted(os.listdir(d))
        except OSError:
            continue
        for name in entries:
            full = os.path.join(d, name)
            if os.path.isdir(full) and os.path.isfile(os.path.join(full, "propainter_nodes.py")):
                return full, name, d
    return None, None, None


def _import_pack(name, pack_dir):
    """Импортирует пак как python-пакет (нужно для относительных импортов внутри пака)."""
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [pack_dir]
        pkg.__package__ = name
        sys.modules[name] = pkg
    return importlib.import_module(name + ".propainter_nodes")


def _pack_modules():
    """Импортирует модули пака ProPainter (сам пак не патчится)."""
    global _PACK
    _install_deform_conv_fallback()
    if _PACK is not None:
        return _PACK
    pack_dir, name, nodes_dir = _find_propainter_pack()
    if pack_dir is None:
        raise RuntimeError(
            "Пакет ComfyUI_ProPainter_Nodes не найден: положите его в custom_nodes "
            "(в нем должен быть файл propainter_nodes.py). Искали в: %s"
            % ", ".join(_custom_nodes_dirs())
        )
    if nodes_dir not in sys.path:
        sys.path.insert(0, nodes_dir)
    try:
        pp_nodes = _import_pack(name, pack_dir)
        pp_infer = importlib.import_module(name + ".propainter_inference")
        pp_img = importlib.import_module(name + ".utils.image_utils")
        pp_models = importlib.import_module(name + ".utils.model_utils")
    except Exception as exc:
        raise RuntimeError("Не удалось импортировать пакет ProPainter (%s): %s" % (name, exc))
    _install_deform_conv_fallback()
    _PACK = (pp_nodes, pp_infer, pp_img, pp_models)
    return _PACK


# ------------------------------------------------------------------ модели
def _get_models(device, fp16, pp_models):
    """Кэш моделей: штатная нода грузит RAFT + flow-модель + ProPainter заново на каждый вызов."""
    key = (str(device), fp16)
    models = _MODEL_CACHE.get(key)
    if models is None:
        models = pp_models.initialize_models(device, fp16)
        _MODEL_CACHE[key] = models
    return models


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


def _is_oom_error(exc):
    msg = str(exc).lower()
    return ("out of memory" in msg) or ("cuda out of memory" in msg) or ("allocation on device" in msg)


def _move_model(obj, device):
    """Переносит модель на device; чинит wrapper-ы, которые не являются nn.Module."""
    if obj is None:
        return False
    moved = False
    try:
        obj.to(device)
        moved = True
    except Exception:
        pass
    for attr in ("model", "fix_raft", "module"):
        inner = getattr(obj, attr, None)
        if inner is not None and hasattr(inner, "to"):
            try:
                inner.to(device)
                moved = True
            except Exception:
                pass
    if hasattr(obj, "device"):
        try:
            obj.device = device
        except Exception:
            pass
    return moved


def _park_models(models, device, attrs=("raft_model", "flow_model", "inpaint_model")):
    """Уводит модели в RAM - освобождает VRAM между этапами и чанками."""
    if device.type == "cpu":
        return
    for attr in attrs:
        _move_model(getattr(models, attr, None), torch.device("cpu"))


def _unpark_models(models, device, attrs=("raft_model", "flow_model", "inpaint_model")):
    if device.type == "cpu":
        return
    for attr in attrs:
        _move_model(getattr(models, attr, None), device)


def _activate_only_model(models, active_attr, device):
    """Держит в VRAM только одну нужную модель текущего этапа, остальные уводит в RAM."""
    if device.type == "cpu":
        return
    for attr in ("raft_model", "flow_model", "inpaint_model"):
        if attr != active_attr:
            _move_model(getattr(models, attr, None), torch.device("cpu"))
    _move_model(getattr(models, active_attr, None), device)


# -------------------------------------------------------------- оптический поток
def _resize_flow(flow, width, height, sx, sy):
    """Растягивает поток с уменьшенной сетки на полный размер (масштаб по осям)."""
    b, t, c, h, w = flow.shape
    x = flow.reshape(b * t, c, h, w).float()
    x = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)
    if c >= 2:
        x[:, 0] *= sx
        x[:, 1] *= sy
    return x.reshape(b, t, c, height, width)


def _shrink_frames(frames, scale):
    """Уменьшенная копия кадров для расчета потока (размер кратен 8 - требование RAFT)."""
    b, t, c, h, w = frames.shape
    x = frames.reshape(b * t, c, h, w).float()
    nh = max(8, int(round(h * scale / 8.0)) * 8)
    nw = max(8, int(round(w * scale / 8.0)) * 8)
    x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
    return x.reshape(b, t, c, nh, nw)


def _process_inpainting(models, frames, flow_masks, masks_dilated, config, pp_infer, flow_scale,
                        park=False, device=None, progress_cb=None):
    """process_inpainting пакета + опциональный поток на уменьшенной копии и поэтапная выгрузка моделей."""
    with torch.no_grad():
        if park and device is not None:
            _activate_only_model(models, "raft_model", device)
        if flow_scale and abs(float(flow_scale) - 1.0) > 1e-3:
            scale = float(flow_scale)
            h, w = frames.shape[-2], frames.shape[-1]
            small = _shrink_frames(frames, scale)
            sh, sw = float(small.shape[-2]), float(small.shape[-1])
            flows_f, flows_b = pp_infer.compute_flow(models.raft_model, small, config)
            del small
            if park and device is not None:
                _park_models(models, device, ("raft_model",))
            gt_f = _resize_flow(flows_f, w, h, w / sw, h / sh)
            del flows_f
            gt_b = _resize_flow(flows_b, w, h, w / sw, h / sh)
            del flows_b
            gt_flows_bi = (gt_f, gt_b)
            del gt_f, gt_b
            _free_vram()
        else:
            gt_flows_bi = pp_infer.compute_flow(models.raft_model, frames, config)
            if park and device is not None:
                _park_models(models, device, ("raft_model",))
                _free_vram()

        if progress_cb is not None:
            progress_cb(0.25)

        if config.use_half:
            frames = frames.half()
            flow_masks = flow_masks.half()
            masks_dilated = masks_dilated.half()
            gt_flows_bi = (gt_flows_bi[0].half(), gt_flows_bi[1].half())

        if park and device is not None:
            _activate_only_model(models, "flow_model", device)
        pred_flows_bi = pp_infer.complete_flow(
            models.flow_model, gt_flows_bi, flow_masks, config.subvideo_length
        )
        del gt_flows_bi
        if park and device is not None:
            _park_models(models, device, ("flow_model",))
            _free_vram()

        if progress_cb is not None:
            progress_cb(0.45)

        if park and device is not None:
            _activate_only_model(models, "inpaint_model", device)
        updated_frames, updated_masks = pp_infer.image_propagation(
            models.inpaint_model, frames, masks_dilated, pred_flows_bi, config
        )
        if progress_cb is not None:
            progress_cb(0.65)

    return updated_frames, updated_masks, pred_flows_bi


def _blend_ramp(prev, new, t):
    """Плавное смешивание перехлеста: t=0 - кадр прошлого чанка, t=1 - текущего."""
    p = prev.astype(np.float32)
    n = new.astype(np.float32)
    return np.clip(p * (1.0 - t) + n * t, 0.0, 255.0).astype(np.uint8)


class ProPainterOutpaintOffload:
    """ProPainter Outpainting с offload-режимом: чанки, выгрузка потока и моделей."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "width": ("INT", {"default": 640, "min": 0, "max": 2560}),
                "height": ("INT", {"default": 360, "min": 0, "max": 2560}),
                "width_scale": ("FLOAT", {"default": 1.2, "min": 0.0, "max": 10.0, "step": 0.01}),
                "height_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                "mask_dilates": ("INT", {"default": 5, "min": 0, "max": 100}),
                "flow_mask_dilates": ("INT", {"default": 8, "min": 0, "max": 100}),
                "ref_stride": ("INT", {"default": 10, "min": 1, "max": 100}),
                "neighbor_length": ("INT", {"default": 10, "min": 2, "max": 300}),
                "subvideo_length": ("INT", {"default": 80, "min": 1, "max": 300}),
                "raft_iter": ("INT", {"default": 20, "min": 1, "max": 100}),
                "fp16": (["enable", "disable"],),
            },
            "optional": {
                "offload_mode": (
                    ["chunked", "chunked+park", "off", "cpu"],
                    {"default": "chunked"},
                ),
                "chunk_size": ("INT", {"default": 10, "min": 2, "max": 300}),
                "chunk_overlap": ("INT", {"default": 2, "min": 0, "max": 64}),
                "flow_scale": ("FLOAT", {"default": 1.0, "min": 0.125, "max": 1.0, "step": 0.125}),
                "model_cache": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "INT", "INT")
    RETURN_NAMES = ("IMAGE", "OUTPAINT_MASK", "output_width", "output_height")
    FUNCTION = "propainter_outpainting"
    CATEGORY = "ProPainter"

    def propainter_outpainting(
        self,
        image,
        width,
        height,
        width_scale,
        height_scale,
        mask_dilates,
        flow_mask_dilates,
        ref_stride,
        neighbor_length,
        subvideo_length,
        raft_iter,
        fp16,
        offload_mode="chunked",
        chunk_size=10,
        chunk_overlap=2,
        flow_scale=1.0,
        model_cache=True,
    ):
        _pp_nodes, pp_infer, pp_img, pp_models = _pack_modules()

        if offload_mode == "cpu":
            device = torch.device("cpu")
        elif model_management is not None:
            device = model_management.get_torch_device()
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        frames = pp_img.convert_image_to_frames(image)
        video_length = len(frames)
        if video_length < 2:
            raise RuntimeError("Нужен ролик длиннее одного кадра, получено %d" % video_length)
        input_size = frames[0].size

        image_config = pp_img.ImageOutpaintConfig(
            width,
            height,
            mask_dilates,
            flow_mask_dilates,
            input_size,
            video_length,
            width_scale,
            height_scale,
        )

        if offload_mode != "off" and model_management is not None:
            try:
                model_management.unload_all_models()
            except Exception:
                pass
            _free_vram(collect_gc=True)

        if model_cache:
            models = _get_models(device, fp16, pp_models)
        else:
            models = pp_models.initialize_models(device, fp16)
        if offload_mode == "chunked+park":
            _park_models(models, device)
            _free_vram()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        print(
            "ProPainterOutpaintOffload: режим=%s, чанк=%d, перехлест=%d, поток x%.3f, "
            "кадров=%d, размер обработки=%sx%s -> %sx%s"
            % (
                offload_mode,
                chunk_size,
                chunk_overlap,
                flow_scale,
                video_length,
                image_config.process_size[0],
                image_config.process_size[1],
                image_config.outpaint_size[0],
                image_config.outpaint_size[1],
            )
        )

        if offload_mode == "off":
            output_frames, output_masks = self._run_single(
                models, pp_infer, pp_img, frames, image_config, ref_stride,
                neighbor_length, subvideo_length, raft_iter, fp16, device, flow_scale,
            )
        else:
            output_frames, output_masks = self._run_chunked(
                models, pp_infer, pp_img, frames, image_config, ref_stride,
                neighbor_length, subvideo_length, raft_iter, fp16, device,
                chunk_size, chunk_overlap, flow_scale,
                park=(offload_mode == "chunked+park"),
            )

        if torch.cuda.is_available():
            print(
                "ProPainterOutpaintOffload: пик VRAM %.2f ГБ"
                % (torch.cuda.max_memory_allocated() / (1024.0 ** 3))
            )

        out_w, out_h = image_config.outpaint_size
        return output_frames, output_masks, out_w, out_h

    # ------------------------------------------------------------------ один проход
    def _run_single(self, models, pp_infer, pp_img, frames, image_config, ref_stride,
                    neighbor_length, subvideo_length, raft_iter, fp16, device, flow_scale):
        n_frames = len(frames)
        pbar = _ProgressHelper(n_frames)
        _unpark_models(models, device)
        cfg = pp_infer.ProPainterConfig(
            ref_stride, neighbor_length, subvideo_length, raft_iter, fp16,
            n_frames, device, image_config.outpaint_size,
        )
        paded_frames, paded_flow_masks, paded_masks_dilated = pp_img.extrapolation(
            frames, image_config
        )
        ft, fmt, mdt, original = pp_img.prepare_frames_and_masks_for_outpaint(
            paded_frames, paded_flow_masks, paded_masks_dilated, device
        )
        updated_frames, updated_masks, pred_flows = _process_inpainting(
            models, ft, fmt, mdt, cfg, pp_infer, flow_scale,
            progress_cb=lambda frac: pbar.set(int(round(n_frames * frac))),
        )
        composed = pp_infer.feature_propagation(
            models.inpaint_model, updated_frames, updated_masks, mdt, pred_flows,
            original, cfg,
        )
        pbar.set(n_frames)
        out_frames, out_masks, _ = pp_img.handle_output(composed, fmt, mdt)
        return out_frames, out_masks

    # --------------------------------------------------------------- чанковая обработка
    def _run_chunked(self, models, pp_infer, pp_img, frames, image_config, ref_stride,
                     neighbor_length, subvideo_length, raft_iter, fp16, device,
                     chunk_size, overlap, flow_scale, park=False):
        video_length = len(frames)
        # outpaint-паддинг считаем один раз на весь ролик (он покадровый)
        paded_frames, paded_flow_masks, paded_masks_dilated = pp_img.extrapolation(
            frames, image_config
        )
        del frames

        chunk_size = max(2, min(int(chunk_size), video_length))
        overlap = max(0, min(int(overlap), chunk_size - 1))
        sub_len = max(2, min(int(subvideo_length), chunk_size))
        neigh_len = max(2, min(int(neighbor_length), chunk_size))
        cur_flow_scale = float(flow_scale)

        pbar = _ProgressHelper(video_length)
        merged = []
        flow_parts = []
        mask_parts = []
        start = 0
        chunk_index = 0
        while start < video_length:
            if video_length - start < 2:
                start = max(0, video_length - 2)
            ov = len(merged) - start
            # гарантируем размер чанка строго больше перекрытия, чтобы не зациклиться после уменьшения чанка
            eff_chunk = max(chunk_size, min(video_length - start, ov + 1)) if ov > 0 else chunk_size
            end = min(video_length, start + eff_chunk)
            eff_len = end - start
            eff_sub = max(2, min(sub_len, eff_len))
            eff_neigh = max(2, min(neigh_len, eff_len))

            cfg = pp_infer.ProPainterConfig(
                ref_stride, eff_neigh, eff_sub, raft_iter, fp16,
                eff_len, device, image_config.outpaint_size,
            )

            ft = fmt = mdt = original = None
            updated_frames = updated_masks = pred_flows = composed = None
            try:
                if not park:
                    _unpark_models(models, device)
                ft, fmt, mdt, original = pp_img.prepare_frames_and_masks_for_outpaint(
                    paded_frames[start:end],
                    paded_flow_masks[start:end],
                    paded_masks_dilated[start:end],
                    device,
                )
                done_base = len(merged)
                new_span = max(1, end - done_base)
                def _sub_prog(frac, _base=done_base, _span=new_span, _end=end):
                    val = _base + max(1, int(round(_span * frac)))
                    pbar.set(min(_end - 1, val) if _end > _base + 1 else val)
                updated_frames, updated_masks, pred_flows = _process_inpainting(
                    models, ft, fmt, mdt, cfg, pp_infer, cur_flow_scale,
                    park=park, device=device, progress_cb=_sub_prog,
                )
                n_ov_pre = min(ov, eff_len) if ov > 0 else 0
                flow_part = (fmt[0, n_ov_pre:, 0] > 0.5).to(torch.uint8).cpu()
                mask_part = (mdt[0, n_ov_pre:, 0] > 0.5).to(torch.uint8).cpu()
                del ft, fmt
                ft = fmt = None
                if park:
                    _free_vram()

                composed = pp_infer.feature_propagation(
                    models.inpaint_model, updated_frames, updated_masks, mdt, pred_flows,
                    original, cfg,
                )
            except (RuntimeError, getattr(torch.cuda, "OutOfMemoryError", RuntimeError)) as exc:
                del ft, fmt, mdt, original, updated_frames, updated_masks, pred_flows, composed, cfg
                _park_models(models, device)
                _free_vram(collect_gc=True)
                if _is_oom_error(exc) and device.type != "cpu":
                    min_chunk = max(3, ov + 1) if ov > 0 else 3
                    if chunk_size > min_chunk:
                        chunk_size = max(min_chunk, chunk_size // 2)
                        overlap = min(overlap, max(0, chunk_size - 2))
                        sub_len = min(sub_len, chunk_size)
                        neigh_len = min(neigh_len, chunk_size)
                        print(
                            "ProPainterOutpaintOffload: нехватка VRAM на чанке %d..%d -> уменьшаю chunk_size=%d, overlap=%d и повторяю"
                            % (start, end - 1, chunk_size, overlap)
                        )
                        continue
                    if cur_flow_scale > 0.251:
                        cur_flow_scale = max(0.25, cur_flow_scale * 0.5)
                        print(
                            "ProPainterOutpaintOffload: нехватка VRAM на чанке %d..%d -> снижаю flow_scale=%.3f и повторяю"
                            % (start, end - 1, cur_flow_scale)
                        )
                        continue
                raise

            n_ov = min(ov, len(composed)) if ov > 0 else 0
            # если composed оказался длиннее/короче ожидаемого eff_len, пересчитываем срез при необходимости
            flow_parts.append(flow_part if n_ov == n_ov_pre else flow_part[:max(0, len(composed) - n_ov)])
            mask_parts.append(mask_part if n_ov == n_ov_pre else mask_part[:max(0, len(composed) - n_ov)])

            if n_ov > 0:
                for j in range(n_ov):
                    t = (j + 1.0) / (ov + 1.0)
                    merged[start + j] = _blend_ramp(merged[start + j], composed[j], t)
                merged.extend(composed[n_ov:])
            else:
                merged.extend(composed)

            del mdt, original, updated_frames, updated_masks, pred_flows, composed
            if park:
                _park_models(models, device)
            _free_vram(collect_gc=True)
            pbar.set(len(merged))
            chunk_index += 1
            print(
                "  чанк %d: кадры %d..%d, накоплено %d/%d"
                % (chunk_index, start, end - 1, len(merged), video_length)
            )
            if end >= video_length:
                break
            next_start = len(merged) - overlap
            if next_start <= start:
                next_start = start + 1
            start = next_start

        flow_masks = torch.cat(flow_parts, dim=0).float().unsqueeze(0).unsqueeze(2)
        masks_dilated = torch.cat(mask_parts, dim=0).float().unsqueeze(0).unsqueeze(2)
        out_frames, out_masks, _ = pp_img.handle_output(merged, flow_masks, masks_dilated)
        return out_frames, out_masks


NODE_CLASS_MAPPINGS = {
    "ProPainterOutpaintOffload": ProPainterOutpaintOffload,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ProPainterOutpaintOffload": "ProPainter Outpainting (offload / chunked)",
}
