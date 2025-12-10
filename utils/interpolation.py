import bisect
import os.path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import v2


def pad_batch(batch, align):
    height, width = batch.shape[-2:]
    height_to_pad = (align - height % align) if height % align != 0 else 0
    width_to_pad = (align - width % align) if width % align != 0 else 0

    crop_region = [height_to_pad >> 1, width_to_pad >> 1, height + (height_to_pad >> 1), width + (width_to_pad >> 1)]
    batch = F.pad(batch, (width_to_pad >> 1, width_to_pad - (width_to_pad >> 1), height_to_pad >> 1, height_to_pad - (height_to_pad >> 1)), mode='constant')
    return batch, crop_region


def load_array(imgs, align=64):
    if imgs.ndim == 3:
        imgs = imgs.unsqueeze(1)
    rgb = v2.RGB()(imgs) / 255
    image_batch, crop_region = pad_batch(rgb, align)
    return image_batch, crop_region


class Interpolation(object):
    """
    Modified from https://github.com/dajes/frame-interpolation-pytorch
    """

    def __init__(self, model_path=None, dtype=torch.half, device='cuda'):
        self.model_path = model_path or os.path.abspath(os.path.join(os.path.dirname(__file__), 'film_net_fp16.pt'))
        self.dtype = dtype
        self.device = device

        self.model = torch.jit.load(self.model_path, map_location=self.device)
        self.model.eval()
        self.model.type(self.dtype)

    def load(self, imgs):
        """imgs: (N, H, W) or (N, 1 or 3, H, W)"""
        self.img_type, self.img_device = imgs.dtype, imgs.device
        self.flag_gray = imgs.ndim == 3 or (imgs.ndim == 4 and imgs.shape[1] == 1)
        img_batch, crop_region = load_array(imgs)
        self.img_batch_list = img_batch.to(dtype=self.dtype, device=self.device)
        self.crop_region_list = crop_region

    def _infer_pair(self, img0, img1, inter_frames):
        results = [img0, img1]

        idxes = [0, inter_frames + 1]
        remains = list(range(1, inter_frames + 1))

        splits = np.linspace(0, 1, inter_frames + 2)

        for _ in range(len(remains)):
            starts, ends = splits[idxes[:-1]], splits[idxes[1:]]
            distances = np.abs((splits[None, remains] - starts[:, None]) / (ends[:, None] - starts[:, None]) - 0.5)
            start_i, step = np.unravel_index(np.argmin(distances), distances.shape)
            end_i = start_i + 1

            x0, x1 = results[start_i], results[end_i]
            dt = x0.new_full((1, 1), (splits[remains[step]] - splits[idxes[start_i]])) / (splits[idxes[end_i]] - splits[idxes[start_i]])
            with torch.no_grad():
                # Note: the different result between is_contiguous=True and is_contiguous=False
                prediction = self.model(x0, x1, dt)

            insert_position = bisect.bisect_left(idxes, remains[step])
            idxes.insert(insert_position, remains[step])
            results.insert(insert_position, prediction.clamp(0, 1))
            del remains[step]

        y1, x1, y2, x2 = self.crop_region_list
        results = [(tensor[0] * 255).byte()[:, y1:y2, x1:x2] for tensor in results]
        return results

    def infer(self, inter_frames):
        frames = []
        for idx in range(len(self.img_batch_list) - 1):
            fs = self._infer_pair(self.img_batch_list[idx: idx + 1], self.img_batch_list[idx + 1: idx + 2], inter_frames)
            frames.extend(fs[:-1])
            if idx == len(self.img_batch_list) - 2:
                frames.append(fs[-1])
        frames = torch.stack(frames, dim=0)
        if self.flag_gray:
            frames = v2.Grayscale()(frames).squeeze(1)
        frames = frames.to(dtype=self.img_type, device=self.img_device)
        return frames

    def run(self, imgs, num_interp):
        self.load(imgs)
        return self.infer(num_interp)


def sim_win(data, win_shape):
    if not hasattr(sim_win, 'unfold') or sim_win.win_shape != win_shape:
        sim_win.unfold = nn.Unfold(kernel_size=win_shape, stride=win_shape, padding=0)
        sim_win.win_shape = win_shape
    t, c, h, w = data.shape
    bias_h, bias_w = (h % win_shape[0]) // 2, (w % win_shape[1]) // 2
    patch_data = sim_win.unfold(data[..., bias_h:, bias_w:].type(torch.float32)).view(t, c, *win_shape, h // win_shape[0], w // win_shape[1])
    return patch_data


def sim_fn(patch_data):
    diff = torch.abs(patch_data[:, 1:] - patch_data[:, :-1])
    diff_mean = torch.mean(diff, dim=(-5, -4, -3))
    return diff_mean


@torch.no_grad()
def sim(source, win, win_shape, inter_frames=63):
    if not hasattr(sim, 'model'):
        sim.model = Interpolation()
    fs = []
    for idx_frame in range(0, len(source) - win + 1):
        interp_imgs = torch.stack([source[idx_frame], source[idx_frame + win - 1]], dim=0)
        sim.model.load(interp_imgs)
        frames = sim.model.infer(inter_frames=inter_frames)
        fs.append(frames)
    fs = torch.stack(fs, dim=0)
    patch = sim_win(fs, win_shape=win_shape)
    similarity = sim_fn(patch)
    return similarity
