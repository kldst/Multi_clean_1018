"""Small helpers shared by the evaluators. Metric names used everywhere:
  SMPL-22  SMPL J_regressor on SMPL-topology (smplx2smpl) vertices, body joints 0..21, root = joint 0
  H36M-14  J_regressor_h36m -> H36M_TO_J14 (the root differs per protocol, see each evaluator)
  PA-      after a similarity (Umeyama / Procrustes) alignment
"""
import pickle

import numpy as np

from multismpl.eval.protocols.common import procrustes, topk_nms3d
from multismpl.paths import PATHS


def load_smplx2smpl():
    with open(PATHS.smplx2smpl, 'rb') as h:
        return np.asarray(pickle.load(h)['matrix'], np.float32)


def load_smpl_jreg():
    with open(PATHS.smpl_neutral, 'rb') as h:
        r = pickle.load(h, encoding='latin1')['J_regressor']
    return np.asarray(r.todense() if hasattr(r, 'todense') else r, np.float32)


def smpl22_metrics(pv_smpl, gv_smpl, smpl_jreg, n=22):
    """SMPL-22 MPJPE / PA-MPJPE (mm) of one matched pair of SMPL-topology meshes (the MAMMA dance definition).
    n=24 (the thesis, --joints 24): all 24 SMPL joints incl. the two hand joints; the keys keep the name smpl22_*."""
    ps, gs = (smpl_jreg @ pv_smpl)[:n], (smpl_jreg @ gv_smpl)[:n]
    ps, gs = ps - ps[0:1], gs - gs[0:1]
    return {'smpl22_mpjpe_mm': float(np.linalg.norm(ps - gs, axis=-1).mean() * 1000),
            'smpl22_pa_mpjpe_mm': float(np.linalg.norm(procrustes(ps, gs) - gs, axis=-1).mean() * 1000)}


JOINTS_HELP = ('SMPL joints of the SMPL-N metric: 24 (default, thesis: all 24 SMPL joints) or 22 (MAMMA dance '
               'definition, the older reported numbers). Key names stay *22*; the json field body_joints says which.')

FF_SELECT = ('top2nms', 'stored')
FF_SELECT_HELP = ("--kind infer (feed-forward score): 'top2nms' (default) = every frame keeps the 2 most present slots "
                  "with 3D NMS (0.25 m), for every dataset incl. singles; each GT person is then matched to the nearest "
                  "prediction. 'stored' = the slots the inference selected for tracking / TTO (e.g. singles --select track).")


def feedforward_selection(d, select='top2nms', stored_is_top2nms=False):
    """Feed-forward prediction of an inference npz -> pose (F,K,72), beta (F,K,10), trans (F,K,3) in the stored
    (camera-0) coordinates. select='stored': the inference's own selection (pose / beta / trans). select='top2nms':
    per frame topk_nms3d(all_presence, all_trans, 2), re-selected from the every-slot arrays all_pose / all_beta when
    they were saved; otherwise the stored selection is used only if it provably is top-2 + NMS (checked against
    all_presence / all_trans, or asserted by the caller with stored_is_top2nms for inference that always used it)."""
    if select == 'stored':
        return d['pose'], d['beta'], d['trans']
    if select != 'top2nms':
        raise ValueError(f'unknown feed-forward selection {select!r}')
    if all(k in d for k in ('all_pose', 'all_beta', 'all_presence', 'all_trans')):
        sel = np.array([topk_nms3d(p, t, 2) for p, t in zip(d['all_presence'], d['all_trans'])])
        fr = np.arange(len(sel))[:, None]
        return d['all_pose'][fr, sel], d['all_beta'][fr, sel], d['all_trans'][fr, sel]
    if d['slots'].shape[1] == 2:
        if 'all_presence' in d and 'all_trans' in d:
            sel = np.array([topk_nms3d(p, t, 2) for p, t in zip(d['all_presence'], d['all_trans'])])
            if np.array_equal(sel, d['slots']):
                return d['pose'], d['beta'], d['trans']
        elif stored_is_top2nms:
            return d['pose'], d['beta'], d['trans']
    raise ValueError('top-2 + NMS needs the every-slot arrays (all_pose / all_beta / all_presence / all_trans) or a stored '
                     'top-2 + NMS selection; re-run the inference, or score the stored selection with --select stored')


def prediction_world(d, kind, select='top2nms'):
    """Inference npz (camera-0 gauge) or fit npz (world) -> pose (F,P,72) world orient, beta (F,P,10), pelvis (F,P,3).
    kind='infer': the feed-forward prediction chosen by `select` (see feedforward_selection)."""
    if kind == 'fit':
        return d['pose'], d['beta'], d['anchor']
    from multismpl.body.body_model import gauge_to_world
    pose, beta, trans = feedforward_selection(d, select)
    pose, pelvis = gauge_to_world(pose, trans, d['E'][0])
    return pose, beta, pelvis
