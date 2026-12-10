"""Video decoding + the training-time crop for one camera, run in a subprocess per view.

MULTISMPL_CROP=letterbox (experiment, default off): instead of the training-time centre crop (short side -> 518, keep
the central square, which drops the image sides), scale the whole image so it fits in 518x518 with the principal
point at the centre (259, 259) and pad the rest with black, so nobody near the image border is cut off.
MULTISMPL_CROP_SPEC=<npz> (experiment): a per-frame moving crop (bench/ego_human/make_crop_spec.py): H (F,V,3,3)
original px -> 518 input px (applied to the image pre-shrunk by `scale`), K (F,V,3,3), E (F,V,3,4); mamma.py then
stores these per-frame cameras in the inference npz."""
import os

import cv2
import numpy as np
import torch

from multismpl.inference.network import image_preprocessor


def letterbox(im, K, size=518):
    """Whole image into a size x size canvas, principal point at the centre, black padding -> (image, K)."""
    H, W = im.shape[:2]
    cx, cy = float(K[0, 2]), float(K[1, 2])
    half = size / 2.0
    s = half / max(cx, W - cx, cy, H - cy)
    ox, oy = half - s * cx, half - s * cy
    A = np.array([[s, 0, ox], [0, s, oy]], np.float64)
    out = cv2.warpAffine(im, A, (size, size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    K2 = np.array([[K[0, 0] * s, 0, half], [0, K[1, 1] * s, half], [0, 0, 1]], np.float64)
    return out, K2


def video_worker(path, cam, n, queue):
    """Decode + crop one camera's video in a subprocess; returns the crop intrinsics with frame 0."""
    try:
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        pre = image_preprocessor()
        spec = os.environ.get('MULTISMPL_CROP_SPEC', '')
        if spec:
            sp = np.load(spec)
            vi = [str(x) for x in sp['views']].index(os.path.splitext(os.path.basename(str(path)))[0])
            Hs, s = sp['H'][:, vi], float(sp['scale'])
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        for f in range(n):
            ok, im = cap.read()
            if not ok:
                raise RuntimeError(f'{path}: decode failed at frame {f}')
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            if spec:
                small = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                img = cv2.warpPerspective(small, Hs[f] @ np.diag([1 / s, 1 / s, 1.]), (518, 518), flags=cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
                Kc = sp['K'][f, vi]
            elif os.environ.get('MULTISMPL_CROP', '') == 'letterbox':
                img, Kc = letterbox(im, np.asarray(cam['cam_int'], np.float64))
            else:
                out = pre.process_one_image(im, None, cam['cam_ext'][:3], cam['cam_int'], np.array(im.shape[:2]), np.array([518, 518]))
                img, Kc = out[0], np.asarray(out[3], np.float64)
            K = Kc if f == 0 else None
            queue.put((f, np.ascontiguousarray(img), K))
        cap.release()
    except Exception as exc:  # noqa: BLE001
        queue.put((-1, str(exc), None))
