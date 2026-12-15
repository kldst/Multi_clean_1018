"""Loss calibration: predictions = GT perturbed by known physical amounts, fed through the real compute_smpl_loss
(train_mamma_joint_4v_ft loss config, Hungarian on, mesh_rot mode like the model). Reports every term per source, plus
the physical pelvis-aligned MPJPE (mm) measured inside the joints3d loss. CPU only.
usage: python calibrate.py OUT_JSON"""
import sys, os, json, types, math
from pathlib import Path
REPO = Path('/mnt/train-data-4-hdd/yian/Multi_SMPL/yian/Multi_clean_1018')
sys.path.insert(0, str(REPO))
os.environ.setdefault('MULTISMPL_PATHS', '/mnt/train-data-4-hdd/yian/Multi_SMPL/yian/Multi_SMPL_clean/configs/paths.yaml')
import numpy as np, torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import default_collate
torch.set_num_threads(10)
import logging; logging.basicConfig(level=logging.ERROR)
from multismpl.train.trainer import Trainer
from multismpl.train.temporal import flatten_temporal_batch_for_framewise_model
import multismpl.train.loss_smpl as LS
from multismpl.body.smplx_body import (set_smplx_model_root, compute_gt_mesh_translate, compute_gt_mesh_rot,
                                       axis_angle_to_rotmat, rotmat_to_axis_angle)

with initialize_config_dir(version_base=None, config_dir=str(REPO / 'configs/train')):
    cfg = compose(config_name='train_mamma_joint_4v_ft', overrides=['debug_max_sequences=60'])
set_smplx_model_root(cfg.smplx_model_dir)
dyn = instantiate(cfg.data.train, _recursive_=False)
concat = dyn.dataset.base_dataset
fake = types.SimpleNamespace(data_conf=cfg.data, normalize_cam=True, scale_by_extrinsics=cfg.scale_by_extrinsics)
smpl_kw = OmegaConf.to_container(cfg.loss.smpl, resolve=True)
smpl_kw.pop('weight', None)
smpl_kw['smplx_model_dir'] = cfg.smplx_model_dir if 'smplx_model_dir' in LS.compute_smpl_loss.__code__.co_varnames else None
if smpl_kw['smplx_model_dir'] is None: smpl_kw.pop('smplx_model_dir')
W = dict(pose=1.0, mesh_translate=smpl_kw['weight_mesh_translate'], presence=smpl_kw['weight_presence'],
         joints2d=smpl_kw['weight_joints2d'], joints3d=smpl_kw['weight_joints3d'], vertices=smpl_kw['weight_vertices'])

# capture physical MPJPE inside the joints3d loss
_rec = {}
_orig = LS.compute_smpl_3d_joint_loss
def _wrapped(pred, gt, batch, **kw):
    p, g = LS._align_joint_pairs(pred, gt, batch, kw.get('normalize_cam', True))
    p, g = LS.subtract_pelvis(p, g, pelvis_ids=kw.get('pelvis_ids', (1, 2)))
    _rec['eucl'] = (p - g).norm(dim=-1).detach()
    _rec['valid'] = (g.abs().sum(-1) > 0)
    return _orig(pred, gt, batch, **kw)
LS.compute_smpl_3d_joint_loss = _wrapped

gen = torch.Generator().manual_seed(0)
def rand_rot(shape, deg):
    axis = torch.randn(*shape, 3, generator=gen); axis = axis / axis.norm(dim=-1, keepdim=True)
    return axis * math.radians(deg)
def compose_aa(aa, noise):
    R = axis_angle_to_rotmat(noise.reshape(-1, 3)) @ axis_angle_to_rotmat(aa.reshape(-1, 3))
    return rotmat_to_axis_angle(R).reshape(aa.shape)

def make_pred(flat, body=0.0, root=0.0, trans_cm=0.0, beta=0.0):
    mt = compute_gt_mesh_translate(flat, normalize_cam=True, use_mamma=True).float()
    mr = compute_gt_mesh_rot(flat).float()
    pose = flat['smpl_pose'].clone().float(); pose[..., :3] = mr
    B, P = pose.shape[:2]
    if body:
        j = pose[..., 3:72].reshape(B, P, 23, 3)
        pose[..., 3:72] = compose_aa(j, rand_rot((B, P, 23), body)).reshape(B, P, 69)
    if root:
        pose[..., :3] = compose_aa(pose[..., :3], rand_rot((B, P), root))
    if trans_cm:
        d = torch.randn(B, P, 3, generator=gen); d = d / d.norm(dim=-1, keepdim=True) * trans_cm / 100.0
        mt = mt + d / flat['avg_scale'].float().view(B, 1, 1)
    bt = flat['smpl_beta'].clone().float()
    if beta: bt = bt + beta * torch.randn(bt.shape, generator=gen)
    has = flat['has_smpl'].float()
    return dict(smpl_pose=pose, pred_pose_0=pose.clone(), smpl_beta=bt, mesh_translate=mt, mesh_rot=pose[..., :3].clone(),
                smpl_presence_logits=has * 16 - 8, pose_enc_list=[torch.zeros(B, flat['extrinsics'].shape[1], 9)], person_mask_logits=flat['person_mask'].float() * 16 - 8)

SCEN = [('GT', {}),
        ('body 5deg', dict(body=5)), ('body 10deg', dict(body=10)), ('body 15deg', dict(body=15)), ('body 20deg', dict(body=20)),
        ('root 5deg', dict(root=5)), ('root 10deg', dict(root=10)),
        ('trans 2cm', dict(trans_cm=2)), ('trans 5cm', dict(trans_cm=5)), ('trans 10cm', dict(trans_cm=10)), ('trans 20cm', dict(trans_cm=20)),
        ('beta 0.5', dict(beta=0.5)),
        ('good: body10 root5 trans5 beta0.3', dict(body=10, root=5, trans_cm=5, beta=0.3)),
        ('ok: body15 root8 trans10 beta0.5', dict(body=15, root=8, trans_cm=10, beta=0.5)),
        ('great: body7 root3 trans3 beta0.2', dict(body=7, root=3, trans_cm=3, beta=0.2))]
KEYS = ['loss_smpl', 'loss_smpl_losses', 'loss_mesh_translate', 'loss_smpl_presence', 'loss_smpl_joints2d',
        'loss_smpl_joints3d', 'loss_smpl_vertices', 'loss_mask']
names = ['mamma_518x518', 'mamma_378x518', 'harmony4d']
batches = list(iter(dyn.batch_sampler))
out = {}
for src in range(3):
    picked = [b[:2] for b in batches if int(np.searchsorted(concat.cumulative_sizes, b[0][0], side='right')) == src][:3]
    flats = []
    for b in picked:
        batch = Trainer._process_batch(fake, default_collate([dyn.dataset[t] for t in b]))
        flats.append(flatten_temporal_batch_for_framewise_model(batch))
    W_img = flats[0]['images'].shape[-1]
    scale = float(torch.cat([f['avg_scale'] for f in flats]).mean())
    res = {}
    for name, kw in SCEN:
        acc = {}
        for f in flats:
            with torch.no_grad():
                d = LS.compute_smpl_loss(make_pred(f, **kw), dict(f), **smpl_kw)
            for k in KEYS: acc.setdefault(k, []).append(float(d[k]))
            e, v = _rec['eucl'], _rec['valid']
            acc.setdefault('mpjpe_gauge', []).append(float(e[v].mean()))
            acc.setdefault('avg_scale', []).append(float(f['avg_scale'].mean()))
        r = {k: float(np.mean(v)) for k, v in acc.items()}
        r['mpjpe_mm'] = r['mpjpe_gauge'] * r['avg_scale'] * 1000
        r['joints2d_px_L1sum'] = r['loss_smpl_joints2d'] * W_img / 2
        res[name] = {k: round(v, 5) for k, v in r.items()}
        print(names[src], f'{name:<36}', ' '.join(f'{k.replace("loss_","").replace("smpl_","")}={res[name][k]:.4f}' for k in KEYS),
              f'MPJPE={r["mpjpe_mm"]:.1f}mm 2D={r["joints2d_px_L1sum"]:.1f}px', flush=True)
    out[names[src]] = dict(avg_scale=scale, W=W_img, results=res)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
