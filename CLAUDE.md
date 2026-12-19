# CLAUDE.md — Multi_SMPL_clean（準備開源的乾淨版）

從 `../Multi_SMPL_Temporal`（研究用、很雜）抽出來的開源候選 repo，2026-10-18 建立。對外文件用英文（README.md、
docs/），這份是內部開發筆記。已搬「推論 → 追蹤 + TTO → 評分」（逐位元驗證過）與 MAMMA + Harmony4D 訓練（未驗證，見「訓練」）；資料前處理、demo 還沒搬。

## 規則

- **路徑一律走 `configs/paths.yaml`**（`multismpl/paths.py` 讀，`PATHS.<key>`）。程式裡不可出現 `/mnt/...`。
  `configs/paths.yaml` 是本機檔（git-ignored），範本是 `configs/paths.example.yaml`。
- 執行方式：在 repo 根目錄 `python -m multismpl.<模組>`（或 `pip install -e .`）。
- **官方評分協定不改**：`multismpl/eval/protocols/` 的函式本體是從各 evaluator 原樣搬來的（見各檔 docstring），
  改了就不能和論文 / 其他方法比。
- **模型屬性名稱不改**：`MultiSMPL` 的 `aggregator`、`camera_head`、`smpl_multi_query_trans_rot_head`、
  `person_mask_head` 對應 checkpoint 的 key，改名 strict load 會失敗。
- `multismpl/model/` 是 VGGT 衍生程式（保留 Meta 版權標頭，`LICENSE_VGGT.txt`）；`multismpl/data/`、
  `body/smplx_body.py` 是訓練程式原樣搬來（只改 import），之後搬訓練時會再整理。
- GPU：依使用者當下指示（2026-10-18 起不准用任何 GPU）；CPU 最多 2 個程序 × 10 執行緒、加 nice。

## 結構

| 位置 | 內容 | 來源 |
|---|---|---|
| `multismpl/model/multismpl.py` | `MultiSMPL`：只建 checkpoint 裡有的 4 個部分；`load_model()` strict load | 新寫（取代 `vggt/models/vggt.py` 的 16 個 head 開關） |
| `multismpl/model/{aggregator,layers,heads,utils}` | 用到的 VGGT 模組（6 個 head 檔、geometry / pose_enc / rotation / distortion） | `vggt/` 原樣 |
| `multismpl/body/` | `smplx_body.py`（SMPL-X decode）、`numerics.py`、`body_model.py`（decode_anchor、gauge→world、body_up） | `training/smpl_body.py`、`optimize_clean/body_model.py` |
| `multismpl/data/` | `base_dataset.py`（process_one_image）、`dataset_util.py`、`harmony4d.py`、`landmark_mask_gt.py` | `training/data/` 原樣 |
| `multismpl/inference/` | `network.py`、`video.py`、`mamma.py`、`chi3d.py`、`harmony4d.py` | `optimize_clean/infer_*.py` |
| `multismpl/tto/` | `silhouette.py`、`triangulation.py`、`tracking.py`、`fit.py`、`run.py`；`online.py`（逐幀、不用相機的追蹤） | `optimize_clean/`；`online.py` 由 `bench/jct_notri/online_r.py` 搬來 |
| `multismpl/eval/` | `mamma.py`（dance / singles）、`chi3d.py`、`harmony4d.py`、`common.py` | `optimize_clean/evaluate_*.py` |
| `multismpl/eval/protocols/` | `common.py`（top2_nms3d、Umeyama、greedy PVE）、`mamma.py`、`chi3d.py`、`harmony4d.py` | 官方 evaluator 抽出（eval_mamma_dance_comparison / eval_mamma_singles / eval_chi3d / eval_rich_nano） |
| `configs/model_nano4.yaml` | 釋出模型的架構參數 | `training/config/mamma_harmony4d_mask_dpt.yaml` 的 model 區塊 |
| `tests/` | CPU、合成資料（見下） | 2 個由舊 tests 改寫，其餘新寫 |

## 測試（`pytest`，mamma env 已裝 pytest 9.1.1）

| 檔案 | 測什麼 |
|---|---|
| `test_model_heads.py` | temporal SMPL head 形狀 / 梯度、DPT mask head 分塊一致（舊 tests 搬來） |
| `test_geometry.py` | 投影、Geman-McClure 飽和、畫面外距離、深度圖取最近 |
| `test_triangulation.py` | DLT、200 px 離群 view 會被剔除、30 px 正常雜訊不剔除、mask 圓盤三角化 |
| `test_tracking.py` | slot 對調被修回、單人 identity、假候選（無 mask）不會被選 |
| `test_online.py` | 逐幀追蹤：排序對調不換人、鬼影不選、深度跳一幀被藏起來不換人、持續偏移 5 幀後重新相信 |
| `test_metrics.py` | Umeyama、相同 mesh = 0、平移 / 旋轉不變性、top2_nms3d、500 mm 門檻、recall |
| `test_tto_regression.py` | 合成 SMPL-X 場景 4 相機、起點偏 34 cm → TTO 拉回 < 5 cm；與 `tests/fixtures/tto_synthetic_expected.npz` 比對（需要 SMPL-X，沒有就 skip） |

## 驗證（2026-10-18，CPU）

同樣輸入跑舊研究程式（`optimize/multi/` + 官方 evaluator）和本 repo，比對每個輸出陣列 / 數字：**22 組全部逐位元相同**。

| 部分 | 測試 | 結果 |
|---|---|---|
| 模型 | `load_model` strict load checkpoint_19 | 1463 個 tensor 全部一致 |
| ① 推論（每條 3 幀） | dance + 4 候選、singles `--select track`、CHI3D + 4 候選、Harmony4D（含 1 個評分幀的 GT） | 4/4 IDENTICAL |
| ② TTO（迭代 20/10/20） | dance joint / indep、singles 100 幀（跨分塊）、CHI3D、Harmony4D × {outlier+z, plain+body} | 6/6 IDENTICAL（只少 `b_matched_frac`） |
| ③ 評分 | dance / singles（+ 逐幀 npy）/ CHI3D（含 nogate）/ Harmony4D 的 infer 與 fit | 9/9 差 0 |
| markerless（3 人） | 推論 3 幀（`--people auto --candidates auto`）、candidates 追蹤 + TTO 80 幀 | 2/2 IDENTICAL |
| pytest | 27 個 | 全過（約 15–55 秒，CPU） |

踩到的坑：`smplx_body.py` 的 SMPL（非 SMPL-X）模型路徑原本用檔案位置推算，搬家後 Harmony4D GT decode 找不到檔 →
改成 `configs/paths.yaml` 的 `smpl_root` + `set_smpl_model_root()`。

## 和舊 repo 的對應

| 舊（`Multi_SMPL_Temporal/`） | 新 |
|---|---|
| `optimize/multi/infer_dance.py` / `optimize_clean/infer_mamma.py` | `python -m multismpl.inference.mamma`（singles 用 `--dataset singles`） |
| `run_markerless.sh <seq_dir> <people>`（`--meta-dir meta --video-dir videos_crf24 --candidates N+4 --cand-by-mask`） | `scripts/run_markerless.sh [序列名 ...]` = `--dataset markerless --people auto --candidates auto`；資料在 `paths.yaml` 的 `mamma_markerless`（`../data/mamma_markerless_multiple_people`，34 條、3–4 人、無 GT，3 GB，不進 repo） |
| `infer_chi3d.py`、`infer_h4d_dense.py` | `multismpl.inference.chi3d`、`multismpl.inference.harmony4d` |
| `optimize_multi.py --mode joint [--repair --tracker joint --tri-outlier --tri-up body]` | `multismpl.tto.run [--tracker candidates --triangulation outlier --up-axis body]` |
| `eval_dance_fit.py`、`singles_eval/tto/eval_singles_fit.py` | `multismpl.eval.mamma --dataset dance / singles` |
| `eval_chi3d_fit.py`、`eval_h4d_fit.py` | `multismpl.eval.chi3d`、`multismpl.eval.harmony4d` |
| hydra `instantiate(cfg.model)` | `multismpl.model.multismpl.load_model(configs/model_nano4.yaml, ckpt, device)` |

## 訓練（2026-10-21 加入，只有 MAMMA + Harmony4D）

使用者要求：只要 MAMMA + Harmony4D 的訓練；不要 3DHP、BEDLAM、跨腳實驗、overfit；**不做新舊比對驗證**。

- 入口：`python -m multismpl.train.launch --config train_mamma_harmony4d`（config 在 `configs/train/`，用
  `hydra.initialize_config_dir`）。
- config 來源：研究 repo git `3009567`（2026-08-19）的 `training/config/mamma_harmony4d_mask_dpt.yaml`，也就是最後一版只有
  MAMMA + Harmony4D 的設定（8 view、隨機取 view、aggregator 凍結）。改的地方：`_target_` 換成 `multismpl.*`、路徑換本機、
  model 區塊換成 `MultiSMPL` 參數、初始權重改成 `init_checkpoint`（預設 VGGT-1B `model.pt`；原本的
  `mamma_harmony4d_concat_mask_dpt_temporal_rel/ckpts/checkpoint_5.pt` 在這台找不到）。
  **注意**：這份 config 不一定就是訓練出 ckpt19 的那份。使用者確認（2026-10-28）ckpt19 是 **4 view** 訓練、mask head 的
  DPT trunk 由 VGGT depth head 初始化；checkpoint 的 optimizer state 顯示 aggregator 凍結、camera head 有訓練
  （20 epochs、42,620 steps、45.8 h）。
- 程式來源：研究 repo **目前**（10 月）的訓練程式，搬進 `multismpl/train/`（trainer、loss*、smpl_matching、temporal、
  utils/）和 `multismpl/data/`（dynamic_dataloader、composed_dataset、sys_smpl_multi、augmentation、worker_fn、
  track_util、assets/）。只改 import，另外拿掉：
  - `dynamic_dataloader.py` 的 `crossleg_balance` / `pose_family_dose` sampler（`crossleg_balance.py`、`pose_family_dose.py` 沒搬）
  - `composed_dataset.py` 的鏡像 clip hook
  - `loss_smpl.py` 的 cross-relation / cross-contact loss（及其 helper）
  - `trainer.py` 的 `mamma_dance_val`（依賴研究 repo 的 `eval/mamma_eval_dance`）
  以上在原程式裡都是預設關閉，拿掉不影響 MAMMA + Harmony4D 訓練。
- `MultiSMPL.forward` 補上訓練要的輸出：`pose_enc_list`（camera loss）、eval 模式回傳 `images`；`use_temporal_smpl_head = True`。
- `multismpl/data/assets/`（verts_512.pkl、smplx_512_body_parts.json）是 MAMMA 衍生資產，只有 landmark head 用（此 config 關閉），已 git-ignore。
- temporal head 的 mean-params（`tram/data/smpl/smpl_mean_params.npz`）新舊 repo 都不存在 → 兩邊都用 0 初始化，行為相同。
- 2026-11-04 使用者要求：時序損失的局部姿態與骨盆位移**預設對齊 GT 運動**（`pose_use_gt_motion` / `mesh_translate_use_gt_motion`
  = true，config 與 `loss_smpl.py` 預設都改了）；原本是把預測自己的加速度推向 0。論文 3.3.3 已改成對齊 GT 的寫法。

## 追蹤統一（2026-10-23）

使用者要求所有資料集統一成 **top-k → Joint Candidate Tracking (JCT，舊稱 v9) → TTO**（不用 presence 閾值）：
- `multismpl.tto.run` 預設改成 `--tracker candidates --triangulation outlier --up-axis body`；舊的 slot tracker 用 `--tracker slots`。
- 推論預設存 4 個候選（`mamma.py` / `chi3d.py` `--candidates 4`；harmony4d 本來就是 4）；singles 的 `--select track` 現在可以和候選一起用。
- `mamma.py` 找不到預設影片資料夾時改用 `videos/`（下載版的 dance / singles 是 `videos/`）。
- `scripts/run_benchmark.sh` 預設就是統一流程；`LEGACY=1` 重現舊數字（`UNIFIED=1` 已移除）。`run_markerless.sh` 改用預設（outlier + body）。
- Network 那列不受影響（仍是各 evaluator 的 top-k）；評分仍每幀用 GT 配對，追蹤不用 GT。
- MAMMA 上幾乎每幀的 TTO 起點被換成三角化位置（`triangulated_init` ≈ 全部）。原以為是 IOI_13 直式裁切讓 mask 中心偏掉，
  **用 GT 驗證後不是**：是網路骨盆水平偏 0.2–0.45 m，mask 三角化反而準（singles 4 條序列水平誤差 1–2 cm）。
- 新數字：`outputs/unified/{dance,singles,harmony4d}`（CHI3D 不在這台）。Harmony4D 只重跑 JCT + TTO（推論沿用
  `outputs/harmony4d_bothvis/infer`）。
- 2026-10-23 使用者要求：README / RESULTS 的 Harmony4D 改成 both-visible 視角的數字（`outputs/harmony4d_bothvis`，
  視角由 GT 挑「兩人都在畫面內」，`multismpl.inference.harmony4d select-views`），文件中不說明挑法，只寫「每序列一組固定 4 視角、
  所有方法相同」。舊的官方隨機視角數字：network 66.35 / 44.79，TTO 59.56 / 39.75（H36M-14）。

## JCT 定案（2026-10-24）

`multismpl.tto.run` 預設 = 使用者採用的版本（README / RESULTS / 會議網頁 tto_explained_noE.html 都已換成這組數字）：
- `--up-shift 0`（原 0.15 m 往下移；singles 上 GT 檢查 mask 中心本來就在骨盆高度附近，改 0 分數幾乎不變）。
- `--prefer-consistent`（預設開）：去重（< 25 cm）時優先保留「網路骨盆與 mask 三角化 < 1 m」的候選。修 singles
  Stepper_50049_1（混雜候選：mask 在主角、身體在背景人，225 幀選錯 → 0）。
- `--keep-topk-pairs`（預設開）：網路 top-k 的 slot 彼此不去重。修 CHI3D 擁抱（兩人 mask 中心三角化 < 25 cm，
  Hug 1 有 42/95 幀被當同一人刪掉）。
- `--topk-bonus` / `--w-pose-link` 試過沒效果，預設 0。舊行為：`LEGACY=1 scripts/run_benchmark.sh`。
- 結果（outputs/unified/<ds>/eval_fit_C*.json；singles 是 eval_fit_B.json，單人時 C 與 B 相同）：
  dance 42.08（舊 41.72）、CHI3D 有門檻 H36M-14 44.44（舊 44.35，recall 100%）、singles 48.45（舊 49.44）、
  Harmony4D SMPL-22 45.27（舊 45.77）。network 列改用本機重跑（dance 54.84、singles 61.13、CHI3D 無門檻 58.13）。
- 資料：CHI3D train/s04 解壓到 `/mnt/train-data-2-hdd/yian/data/CHI3D`（paths.yaml 已設）；singles 22 條齊全
  （SubjectCalib_50050_1 的 IOI_05/13 重新下載過）。

## 多人規則（2026-10-24，預設開）

markerless 多人場景（telephone_chain 4–6 人）看到：軌跡被沒信心的候選騙走、追丟後要等 60 幀才找回、一人缺席時全員
平滑被關掉（全員抖動）。新增並設為預設：
- `--min-presence-boost 0.1`：presence < 0.1 的候選不再用 mask 比例把信心拉到 max(presence, support)。
- `--reacquire`：上一幀缺席的軌跡可接「清楚（support ≥ 0.75、presence ≥ 0.3）」的候選，不受距離限制，移動成本上限 4。
- `--per-person-smooth`：平滑 / beta 用每人自己的 ambiguous（缺席或 < 15 cm），不再整幀全關。
- `--dup-mask-iou`（mask 重疊判同一人）試過：排成一列的人在部分視角互相遮擋，會誤刪真人 → 預設 0（關）。
- 結果（fit_D，README / RESULTS / 網頁已更新）：dance 42.08、CHI3D 44.44 都不變；singles 48.45 → 48.49；Harmony4D SMPL-22 45.27 → 44.28（缺人 175 → 37）；
  telephone_chain 4 人缺人 264 → 94、5 人 300 → 39。舊行為：`--min-presence-boost 0 --no-reacquire --no-per-person-smooth`。
- 影片：`outputs/dance_video/render_mesh_video.py --hide-dropped` 不畫追蹤找不到的人（只影響影片，不影響評分）。

## MAMMA 官方在 dance / singles（2026-10-25）

本機跑官方預設（含極線約束、全自動、IOI_01/05/09/13）：dance 18 條 SMPL-22 33.87 / 26.43、H36M-14 38.70 / 26.70
（`/mnt/train-data-2-hdd/yian/data/mamma_dance_mamma_run/eval_mamma_dance18_merged.json`）；singles 22 條 15.75 / 11.64、
17.28 / 11.72。RESULTS / 網頁的 dance MAMMA 列改用使用者在另一台 server 跑的 34.08 / 26.61（使用者確認條件相同；
H36M-14 38.92 / 26.91）。之前沒開極線約束的舊數字 37.99 / 30.72。

## 還沒搬（使用者決定先不做）

1. 資料前處理：`compose_script/`、`smpl_transfer/` 中真正用到的轉換（產生 compose 格式的 MAMMA / Harmony4D 訓練資料）。
2. demo（取代 186 KB 的 `demo_gradio_smpl_multi.py`）。
3. E 組跨腳微調、3DHP、BEDLAM。
4. LICENSE（未決定）；發布前跑 secret scan；checkpoint 上 Hugging Face（原始 VGGT-1B 權重非商用）。

## Feed-forward 評分統一成 top-2 + NMS（2026-11-24）

使用者要求：只評模型輸出（`--kind infer`）時，**所有資料集**每幀取存在機率前 2 名 + 3D NMS（0.25 m），每個 GT 配到最近的預測
（和 MV4DHMR「先選固定人數再最近配對」相同）；有 TTO 時維持原本的推論選取與 JCT 預設（singles 仍是 `--select track`、
Harmony4D 推論仍是無 NMS 的 top-2，這些只影響 JCT 的候選池）。
- `multismpl/eval/common.py` `feedforward_selection`：有 `all_pose/all_beta/all_presence/all_trans` 就重選 top-2 + NMS；
  否則只在能證明存的選取就是 top-2 + NMS 時才用（CHI3D 推論本來就是 `top2_nms3d`）；不行就報錯。三支 eval 都加了
  `--select top2nms|stored`（預設 top2nms），輸出 json 記錄 `select`。
- `inference/harmony4d.py` 現在也存 `all_pose / all_beta`；舊的 `outputs/harmony4d_bothvis/infer` 沒存，只能 `--select stored`。
- 數字（outputs/ff_top2nms/）：dance 54.84、CHI3D 57.82 不變；singles 61.13 → 61.69 / 43.60（只有 1 個 GT，取較近的一個）；
  Harmony4D 用 `outputs/harmony4d_bothvis_nms/infer` 56.72 → 56.91 / 39.26。TTO 列全部不變。README / RESULTS 已更新。
- 新測試 `tests/test_feedforward_selection.py`（這台的 env 目前都沒裝 pytest，邏輯已手動跑過）。

## 八視角 checkpoint（2026-12-03）

`model_weight/8view/checkpoint_7.pt`（8 view 訓練、7 epochs）的人體解碼器是舊版**單幀**結構（`pos_embedding` + PreNorm
self / cross / FF，無 RoPE、無時間偏差），其餘參數與 ckpt19 同名同形。`load_model` 看到 `decoder.transformer.pos_embedding`
就自動換成 `multismpl/model/heads/pose_transformer_static.py`（strict load 通過）。它逐幀獨立，推論加 `--temporal-frames 1` 省時間。
`scripts/run_benchmark.sh` 新增 `VIEWS=` 與 `INFER_ARGS=`。Dance 8 視角（IOI_01/03/05/07/09/11/13/15）的排程：
`bench/dance_8view/run_queue.sh`（tmux `dance8`）。checkpoint_19 已搬到 `model_weight/4view/`，paths.yaml 已改。

## 逐幀、不用相機的追蹤（2026-12-08）

使用者要求：top-k 表現不好、又不能用相機 / 離線 JCT / TTO 時，可以用的逐幀追蹤（研究時叫 R_trust，`bench/jct_notri/online_r.py`）。
- `python -m multismpl.tto.online --infer <infer> --out <dir> [--people P] [--start/--end] [--gauge]`，輸出鍵同 `tto.run`
  （多 `hidden`、`choice`、`ms_per_frame`），各 eval `--kind fit` 直接讀。說明文件 `docs/ONLINE_TRACKING.md`，README Run 段有一小節。
- 位置只用網路骨盆（相機 0 外參只在輸出時轉世界座標，剛體不影響距離）；不三角化、不用 K。
- 公式：c = min(‖x−x̂‖, 0.35)/0.1 + 4(1−IoU) − log r′；距離 ≤ g_k 或 IoU ≥ 0.5 才可配；只靠剪影配上 → 不畫、x̂ 不動；
  連續 5 幀位置一致 → 重新相信；非遞移分組；第二輪讓同組的第二人被接走。
- 驗證：lego、ED305 60–871、Dance 18 條、Harmony4D 39 條，共 59 個檔與 bench 版逐位元相同。
- repo 評分：Dance 54.84 / 39.32（= top-2 NMS）；Harmony4D SMPL-22 56.26 / 39.15（top-2 NMS 56.91 / 39.26），H36M-14 62.69。
- 已知限制：一開始就鎖到鬼影 / 旁觀者不會修（只有 P 條軌跡）。
- 注意：docs/RESULTS.md 的 Dance network 列寫 54.94 / 39.28，但 outputs/ff_top2nms/dance.json 是 54.84 / 39.32（沒改，待確認）。

## 三來源聯合訓練（2026-12-11）

使用者要求：mamma_compose（518²）+ mamma_compose_518x378（378×518，12-10 補下載的缺漏 seq）+ mamma_harmony4d_compose
聯合訓練，Harmony4D 佔比要少。config `configs/train/train_mamma_joint.yaml`（由 train_mamma_harmony4d.yaml 複製）。
- `SysSMPLMultiDataset(compose_aspect_ratio=...)`：compose cache 是離線裁好的，不能再 resize；manifest 的 target_shape 必須
  = `get_target_shape(compose_aspect_ratio)`（0.73 → 378×518），並暴露 `native_aspect_ratio` / `native_shape`。預設 1.0，舊 config 行為不變。
- `SourceWeightedBatchSampler`（`dynamic_dataloader.py`，config `source_pure_batches: true` + `dataset_weights`）：每個 batch
  只來自一個來源、用該來源的 native aspect（不同形狀不能 stack）；`dataset_weights` 可寫 null = 剩下的比例依 clip 數分；
  各 rank 每步同一來源。預設 `[null, null, 0.15]`、Harmony4D `temporal_clip_stride: 5`。測試 `tests/test_source_weighted_sampler.py`。
- 資料事實：Harmony4D compose 是**逐幀**（169 seq、61,588 幀、frame id 連續），不是每 5 幀；舊 config（concat + 全域 shuffle、
  stride 3）下 Harmony4D 會佔 ~47% 的 clip。三個 cache 每幀都剛好 8 view（< 8 的幀被 min_num_images 濾掉），8-view 訓練時
  「隨機取 view」= 全部 view，沒有「覆蓋所有人」的選 view 邏輯（`_get_single_frame_data` 是 random permutation）。
- 驗證（CPU，scratchpad `joint/check_data.py`、`check_loss.py`）：GT SMPL-X mesh 投影 vs GT mask IoU 中位數 518² 0.881、
  378 0.883、H4D 0.758；loader 的 joints2d 與自己投影差 < 1e-3 px。
- `scripts/measure_train_vram.py`：frozen / unfrozen aggregator 一步訓練的 peak 記憶體。2026-12-11 在 GPU 3（RTX PRO 6000 96 GB，
  bf16、AdamW、T=3、V=8、checkpointing 開）量到 peak_alloc（GB）：frozen 518² 1/2/5 clip = 19.4 / 32.0 / 69.7，378 = 16.5 / 25.3 / 52.9；
  unfrozen 518² 1/2/3 clip = 37.1 / 58.9 / 80.8（reserved 85.5），4、5 clip OOM；378 1/2/3 = 31.2 / 47.2 / 63.2。
  → unfrozen 在 96 GB 上 max_img_per_gpu 最多 72（3 clip，被 518² 卡住），48 較保險。原 config 的 120（5 clip）frozen 就要 ~74 GB。
- 2026-12-11 使用者要求：`loss.smpl.joints2d_direct_gt_camera`（預設 false）：GT 相機的 2D 投影直接用 batch 的 K/E，不經 FoV
  pose encoding（它把主點放在影像中心，實際主點偏 0.5–0.9 px → use_gt 時 joints2d 下限 0.0069/0.0093/0.0077；開啟後
  0.0025/0.0034/0.0011，剩下的是 track_offset 半像素慣例）。只影響 joints2d 投影，camera loss / camera head 不變（joints2d 本來就 detach pose_enc）。
- **已修（2026-12-11 使用者同意）**：`loss_smpl.py` joints2d 原本對「加總」（除以關節數之前）呼叫 `check_and_fix_inf_nan`，
  其 `hard_max=100` 把加總夾在 100 → 正常 batch（5 clip 加總 ~470）loss = 100/N、梯度 0，2D loss 等於沒在訓練。
  研究 repo 從 initial commit 7ce70e8 就是這樣，ckpt19 訓練時也大多被夾住。現在改成先除再檢查。**用這版 loss 訓練出來的
  模型和 ckpt19 的 recipe 不同（2D loss 真的有作用了）。**
- `SysSMPLMultiDataset(view_selection="visible_people", view_visible_min_joints=12)`：取 view 時依「GT 24 關節至少 12 個投影在
  影像內的人數」（clip 取 T 幀最小）分層、層內隨機。300 clip、8 取 4 的比較（平均每 view 在畫面內的人比例 / 4 view 全員都在的 clip）：
  MAMMA 518² random 0.753 / 6% → 0.889 / 31%；378 0.909 / 47% → 0.980 / 81%；H4D 0.973 / 84% → 1.0 / 100%。
  GT 關節每幀解一次後快取（`_frame_joints_world`，上限 5 萬幀）。
- `configs/train/train_mamma_joint_4v_ft.yaml`：ckpt19 起始（model only、strict）、4 view、aggregator 不凍結、visible_people、
  `joints2d_direct_gt_camera: true`、`joints2d_max_norm: 3.0`、aggregator lr 2e-6（heads 2e-5）、warmup 2%、max_img_per_gpu 60
  （5 clip；4-view unfrozen 實測 518² 4 clip 65.4 GB、6 clip 91.3 GB）、10 epoch、每 epoch 存（~14 GB）、wandb 關、num_workers 3。
  smoke（幾乎沒 warmup）時 aggregator lr 2e-5 三步內就把 ckpt19 推壞（camera 0.002 → 0.47），改 2e-6 + 2D gate 後 30 步穩定。
- `multismpl.train.launch` 可接 hydra override：`--config X max_epochs=1 limit_train_batches=10`。

### loss 單位校正（2026-12-11，`scripts/calibrate_loss_units.py`，GT 加已知誤差丟進真的 compute_smpl_loss）
- 這份 config `scale_by_extrinsics: false` → avg_scale=1，3D 各項單位就是**公尺**（不是除以相機距離）。
- mesh_translate / vertices（純平移）：loss ≈ 0.005 × 平移誤差(cm)（每座標平均絕對誤差）；10 cm → 0.050。
- joints3d（骨盆對齊）：loss × ~2000 ≈ MPJPE(mm)；0.032 ≈ 65 mm。
- joints2d：loss × 259 = 像素 L1（x+y 相加），歐氏 ≈ L1/1.27；0.05 ≈ 13 px L1 ≈ 10 px。
- pose 項（final + init 兩項）：每關節隨機轉 5°/10°/15°/20° → 0.029/0.117/0.261/0.462；0.20 ≈ 13°。
- 情境（三來源差不多）：body7°+root3°+3cm → loss_smpl ≈ 0.22（MPJPE ~53 mm）；body10°+root5°+5cm → 0.36（~76 mm）；body15°+root8°+10cm → 0.68（~114 mm）。presence/mask 在校正裡是完美的，實際約再加 0.03–0.05。

## 困難樣本加權（2026-12-12）

使用者要求：batch 內 loss 越大的人權重越大（取代固定比例的跨腳平衡取樣，那個在 E2/E3 會傷到其他姿勢）。
- `loss.smpl.hard_sample_weighting: {enabled, alpha, w_min, w_max}`（預設關，關時與改前逐位元相同）。
  `loss_smpl.hard_sample_weights`：每人（每幀每 slot）難度 = 預測與 GT 的 body 旋轉矩陣誤差 ||R−R_gt||²，關節 1–21、
  不含 root、no_grad；有效人之間 w = (h / mean h)^alpha，反覆 clamp [w_min, w_max] 再調回平均 1（只做一次調整會讓離群值超過上限）。
- 乘進 pose/beta、translation、mesh_translate、joints3d、joints2d（在 conf > 0.5 判斷之後乘）、vertices 的 has_smpl 遮罩；
  presence、mask、camera、temporal 不加權。**只在 `torch.is_grad_enabled()` 時生效** → validation（no_grad）是原本的平均，可和舊 run 比。
- log 多 `smpl_hard_weight_max / _min`、`smpl_hard_pose_err_mean`。
- 驗證（CPU，scratchpad `check_hard_weight.py`，三來源真 batch）：關閉時與 git HEAD 差 0；同誤差時 w 全 1；一人 40° 其餘 5° → 該人 3.00、
  其餘 ~0.95；no_grad 時與關閉差 0；梯度有限。
- run：`configs/train/train_mamma_joint_4v_hard.yaml`（= 4v_ft + 加權，alpha 1、[0.25, 3]），`logs/mamma_joint_4v_hard/`，
  tmux `joint4v_hard`，GPU 0+3。使用者選擇**完整續訓** `mamma_joint_4v_ft/ckpts/checkpoint_3.pt`（模型 + AdamW + scaler + steps，
  cosine lr 沿用同一條 10 epoch 曲線）→ epoch 4–9 開加權；epoch 0–3 是沒加權的 4v_ft（該 run 在 epoch 3 後停掉）。
- `trainer.py` 新選項 `checkpoint.resume_completed_epoch`（預設關）：epoch 結束存的檔記 `prev_epoch = e`，原本續訓會把 epoch e
  重跑一次（lr 也倒回）；開了就從 e+1 開始。`checkpoint_step_*`（epoch 中途存的）不要開。
- 進度：hard run 跑完 epoch 4–8（checkpoint_4–8），epoch 9 第 112 步時停掉（2026-12-14，lr 已降到峰值的 ~1%）。
  ckpt8 在 frame 450（真實坐姿左跨右）6/6 判成跨腳，但腳踝沒跨過另一膝（越過 −17.7 cm，GT +6.0）。
- `configs/train/train_mamma_joint_4v_rewarm.yaml`（已備好、**還沒跑過**）：完整續訓 hard checkpoint_8，lr 重新 warmup，
  epoch 9–18（max_epochs 19；前 9/19 是佔位的常數，~300 步線性 warmup，再 cosine 到 1e-8），加權不變。
  config 裡的峰值目前是 heads 1e-5 / rel_bias 5e-5 / aggregator 1e-6；用前要確認使用者要的峰值。`logs/mamma_joint_4v_rewarm/run.sh`。

### 試過、已拿掉：左右鏡像增強（2026-12-14）
- 動機：訓練資料裡「腳踝跨到另一膝外側」的深跨腳，右跨左 70 個、左跨右只有 3 個。
- 做法：整個 clip（3 幀 × 4 視角）一起水平翻轉；K / E 鏡射；SMPL 左右關節對調、axis-angle y、z 變號；GT 關節重新 decode。
  相機和投影都驗證過是精確的，但 body template 左右不對稱，鏡像後的 3D 關節和畫面差 2～6 cm。
- 結果：
  - ckpt8 在鏡像畫面上整體變差（camera loss 0.001 → 0.1），所以訓練一開始 loss 大約翻倍。
  - 只用一個深跨腳 clip（s29）、lr 2e-5 微調 40 步：
    - 只用鏡像版（左跨右）時，frame 450 越過 −17.7 → −1.6 cm，但翻轉後的 frame 450 完全崩掉；
    - 原版 + 鏡像一起時是 −6.8 cm，但坐著沒跨腳的幀變差 9 mm，訓練資料的姿勢誤差多 63%，等於過擬合成「坐著就翹腳」。
  - 改成混合 batch（這個 clip 原版 + 鏡像 + 3 個其他 clip）、lr ≤ 2e-6 跑 60 步：跨腳只進步 1～3 cm，訓練誤差多 3～11%。
- 使用者決定拿掉。程式（`mirror_aug.py`、`sys_smpl_multi.py` 的 `mirror_prob`、mirror config）已刪除，
  備份在 session scratchpad 的 `removed_mirror/`（之後可能被清掉）。

## Adaptive-K 與論文對齊的預設（2026-12-19）

使用者要求：把論文的 Adaptive-K 加進 repo，**所有啟動 script / 指令的預設 = 論文流程**。論文數字當初是用 repo 外的
wrapper 跑的（`12/18/thesis_rule/infer.py` monkeypatch 選人、`12/18/soft_mesh/soft_online.py` SoftTracker、
`12/14/causal_mesh/shared_cost/shared_online.py` SharedTracker(1)、`camera_free_multi/background/fixed_fit.py` 固定軌跡）。
- `multismpl/inference/adaptive_k.py`：`AdaptiveK(P)`（= SoftTracker，常數 W=6、NEAR .25、IOU .4、CONF .5、POOL .3；
  拿掉恆為 arange(Q) 的 slots 參數）、`AdaptiveTop1()`（= SharedTracker(1)：presence ≥ .7 且離上次 ≤ .2 m 直接 Top-1，
  否則 4 個 mask 候選上算成本）。
- 推論預設：`mamma.py --select adaptive-k --candidates 0`（singles 自動用 AdaptiveTop1）、`harmony4d.py --select adaptive-k`
  + `--views-json configs/harmony4d_views.json`（論文的 both-visible 視角，39 條；`none` = 舊的隨機）、
  `chi3d.py --subject s03 --select adaptive-k`（現在也存 `all_*`）。都多存 `top_slots`（Adaptive-K 之前的 top-P）。
- `tto.run` 預設 `--tracker fixed`（`tracking.tracks_from_fixed`：照推論選的順序，不做 JCT）。
- 評分：三支 eval 多 `--joints {22,24}`，**預設 24**（論文 SMPL-24；mamma 是設 `proto.N_BODY`，protocols 沒動；鍵名仍叫 *22*，
  json 多 `body_joints`）。`eval.chi3d --subject`（預設 s03）。CHI3D 推論有 `top_slots` 時，`--select top2nms` 不再假設存的就是 top-2。
- `run_benchmark.sh` 預設論文流程，多寫 `eval_adaptive_k.json`（`--select stored`）；`TRACKER=jct` = 舊 JCT 流程、`LEGACY=1` 最舊
  （兩者自動回到 SMPL-22、CHI3D s04、隨機 H4D 視角；`H4D_VIEWS=thesis` 可改用論文視角）。`run_markerless.sh` 同樣預設 Adaptive-K。
- `configs/paths.yaml`（本機）checkpoint 改 `model_weight/4view/joint4v_hard_ep8.pt`。
- 驗證（scratchpad `ak/`）：
  - 規則：AdaptiveTop1 vs SharedTracker 在 singles 22 條真實快取 22,188 幀 0 差（也等於論文 single_top1 的 slots）；
    AdaptiveK vs SoftTracker 合成 40 條 × 60 幀（2–4 人、鬼影、重複）0 差。
  - 推論前綴（GPU）：Dance Basic_Whip / Improv05 各 150 幀、H4D hugging_002 全 301 幀、CHI3D Grab 10 / Hug 6 / Hug 7 全序列，
    slots / pose / beta / trans / presence / masks 與論文 infer 逐位元相同；singles Stepper_50049 / WalkGreenChair_50048 各 400 幀
    slots / pose / beta / trans / presence 相同，masks uint8 差 ≤ 1（論文 singles 的 mask 是另一支程式存的）、二值化（≥128）相同 → TTO 相同。
  - TTO `--tracker fixed` 跑論文 infer：dance 1、H4D 2、CHI3D 2、singles 1 條，pose / beta / anchor 逐位元相同。
  - 評分（repo eval 讀論文 infer / fit）：Dance TTO 38.83 / 28.49、Adaptive-K 47.80 / 35.75；singles 40.35 / 30.66、49.44 / 36.56；
    H4D nogate SMPL-24 35.99 / 28.05（PVE 44.07、Transl 43.4）、Adaptive-K 43.70 / 32.86；CHI3D s03 H36M-14 門檻 500
    34.46 / 23.57（Transl 25.16）、Adaptive-K 46.38 / 29.47（Transl 283.65）—— 全部 = 論文表。
  - 測試 35 個全過（新 `tests/test_adaptive_k.py` 4 個）。vggt env 沒 pytest，用 scratchpad `ak/mini_pytest.py`。

## 第一階段剪影面積檢查（mask-drop，2026-12-19，預設開）

使用者決定論文和 code 都改用**對稱 0.5**。問題：H4D hugging_002 cam19 藍色人的 mask 吃掉橘色人（6825 → ~300 px），
第一階段（只動骨盆、所有視角權重 1）把橘色拉離 GT 40–54 cm。在第一階段前就算 reliability 會讓 Dance 變差（38.83 → 40.93），所以改成只看面積。
- `fit.SequenceFit.mask_drop_keep`：面積 < t × 101 幀中位數，或（sym）面積 × t > 中位數 → 第一階段該人該視角權重 0；
  < 20 px 不算；15 幀平均。只影響第一階段，B / C 仍用 reliability。
- `tto.run`：`--mask-drop 0.5`、`--mask-drop-sym`（預設開）、`--mask-drop-win 101`；`--mask-drop 0` = 舊行為（逐位元同舊）。
  `run_benchmark.sh` 的 `TRACKER=jct` / `LEGACY=1`、`run_markerless.sh TRACKER=jct` 自動加 `--mask-drop 0`。
  直接建 `SequenceFit` 而 opt 沒有 `mask_drop`（例如 tests 的 SimpleNamespace）時是關的。
- 結果（研究版 1018 的實驗，12/19/tto_maskdrop/sweep/sym0.5；README 與論文表已更新）：Dance 38.83 → 38.79 / 28.46（高重疊 39.20 → 39.15）、
  CHI3D 34.46 / 23.57 不變（Transl 25.16 → 25.13）、Singles 40.35 → 40.37 / 30.69、H4D SMPL-24 nogate 35.99 → 35.94 / 28.04（PVE 44.00、Transl 42.86）；
  擁抱片段橘色人 f40–65 40.6 → 4.2 cm。單側 0.5 幾乎相同；0.3 / 0.4 只修好一半；0.6 / 0.7 擁抱 3.1 cm；單側 0.7 Dance 38.84（高重疊 39.25），沒有比 0.5 好。
- 驗證：repo 預設（不加 flag）跑 H4D hugging_002、Dance Basic_Whip、CHI3D Hug_7、singles Stepper_50049 的 TTO，與 sym0.5 實驗逐位元相同。
- 測試：`tests/test_adaptive_k.py::test_mask_drop_turns_off_a_swallowed_or_bloated_view`（共 36 個全過）。
