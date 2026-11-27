#!/bin/bash
# 重現最終上傳檔（Public 0.8543667，Public 排行榜第 27/136 名）。在專案根目錄執行：bash run_final.sh <階段>
# 官方 CSV 放在 data/raw/。Public 與 Private 兩個候選池各自訓練、各自打分，從不混用。
#
# 只想用已訓練好的模型產生上傳檔：prepare → features → release（模型請先依 weights/README.md 下載）
# 從頭訓練：prepare → policy → base → old → pool → policy_fold0 → big → trunk → pp → submit
set -e
cd "$(dirname "$0")"
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python)}
STORES="cand_public cand_private test_public test_private cand_public2 cand_private2 test_public2 test_private2"

case "$1" in
  prepare)      # 官方 CSV → GameStore（訓練集、原測試集、新增測試集），並印出測試集檢查
    $PY pipeline/preprocess.py --only train
    $PY pipeline/preprocess.py --only candidates
    $PY pipeline/preprocess.py --only test
    $PY pipeline/preprocess.py --only candidates --ver 2
    $PY pipeline/preprocess.py --only test --ver 2
    $PY pipeline/inspect_test_data.py ;;

  # ---------- 用已訓練模型直接產生上傳檔 ----------
  features)     # 以 weights/policy.pt 為候選與測試題算落子品質特徵
    $PY pipeline/policy_features.py --ckpt weights/policy.pt --stores $STORES ;;
  release)      # 用 weights/ 的模型產生上傳檔。pp 分數可直接用 scores/，或加 RECOMPUTE_PP=1 由 weights/pp_a_head.pt 重算
    mkdir -p submissions
    for s in public private; do
      $PY pipeline/predict.py --split $s --ckpts weights/final.pt --fusion configs/fusion.json --tta 4 --out submissions/$s.csv
    done
    for p in public2 private2; do
      if [ "$RECOMPUTE_PP" = 1 ]; then
        $PY pipeline/playerpol_score.py --head weights/pp_a_head.pt --pool $p --mode real --out scores/src_pp_real_$p.npz
      fi
      CK="weights/u1_$p.pt"
      # 計分版本的 public2 另含大型編碼器；它的權重已不在，若依 big 階段重訓後放到 weights/u1big_public2.pt 就會一併使用
      [ $p = public2 ] && [ -f weights/u1big_public2.pt ] && CK="$CK weights/u1big_public2.pt"
      $PY pipeline/predict.py --split $p --ckpts $CK --fusion configs/fusion_pool_pp.json --tta 4 \
        --extra pp=scores/src_pp_real_$p.npz:pp --out submissions/$p.csv
    done
    $PY pipeline/make_submission.py --dir submissions ;;

  # ---------- 從頭訓練 ----------
  policy)       # 分棋力落子模型（落子品質特徵）＋各資料集特徵：約 2.5 小時
    $PY pipeline/train_policy.py
    $PY pipeline/policy_features.py --stores train $STORES ;;
  base)         # 基底風格編碼器：全部訓練玩家、12 萬步，約 12 小時
    $PY pipeline/train.py --name final --fold -1 --resume ;;
  old)          # 原測試集（pub_、priv_）：基底編碼器 + 檢索
    mkdir -p submissions
    for s in public private; do
      $PY pipeline/predict.py --split $s --ckpts runs/final/last.pt --fusion configs/fusion.json --tta 4 --out submissions/$s.csv
    done ;;
  pool)         # 新增測試集：每池用該池候選的全部 10 盤微調（U1）；每池約 3.5 小時。種子 7 只有 submit_ens2 會用到
    for p in public2 private2; do
      $PY pipeline/make_pool_split.py --store cand_$p --all --out runs/poolall_$p.json
      for seed in 2026 7; do
        n=$([ $seed = 2026 ] && echo u1_$p || echo u1s2_$p)
        $PY pipeline/train.py --name $n --fold -1 --init runs/final/last.pt --pseudo runs/poolall_$p.json \
          --steps 40000 --lr 1.5e-4 --warmup 500 --black-p 0.5 --opening-drop-p 0.2 --pool-boost 30 --seed $seed
      done
    done ;;
  policy_fold0) # 大型編碼器第一段在 fold 0 上訓練（留 400 位驗證玩家選最佳步數），需要排除驗證玩家的落子特徵
    mkdir -p data/processed_fold0/train
    for f in data/processed/train/*.npy; do
      [ "$(basename "$f")" = policy.npy ] || ln -sf "$(realpath "$f")" data/processed_fold0/train/
    done
    $PY pipeline/train_policy.py --exclude-fold 0 --out runs/policy_fold0
    $PY pipeline/policy_features.py --processed data/processed_fold0 --ckpt runs/policy_fold0/policy.pt --stores train ;;
  big)          # 大型編碼器（寬 512、10 層），只用於 public2：fold0 從頭（取驗證最佳）→ 全資料續訓 → public2 候選池微調；約 2–3 天
    B="--d-model 512 --layers 10 --heads 8 --emb-dim 512 --max-len 240 --grad-ckpt"
    $PY pipeline/train.py --name big_fold0 --resume --processed data/processed_fold0 --fold 0 --eval-v2 $B \
      --black-p 0.5 --opening-drop-p 0.3 --steps 150000 --lr 2e-4 --warmup 4000 --eval-every 10000
    $PY pipeline/train.py --name big_fullb --resume --fold -1 $B --init runs/big_fold0/best.pt \
      --black-p 0.5 --opening-drop-p 0.3 --steps 80000 --lr 8e-5 --warmup 1000 --clip 1.0 --min-scale 8 --eval-every 10000
    $PY pipeline/train.py --name u1big_public2 --fold -1 --init runs/big_fullb/last.pt --pseudo runs/poolall_public2.json $B \
      --clip 1.0 --min-scale 8 --steps 25000 --lr 8e-5 --warmup 500 --black-p 0.5 --opening-drop-p 0.2 --pool-boost 30 ;;
  trunk)        # 棋力條件落子骨幹（排除 400 位驗證玩家）：約 40 小時
    (cd rank_trunk && mkdir -p models && $PY train_policy_v2.py --data ../data/processed/train \
      --filters 192 --blocks 15 --rank-blocks 6 --steps 250000 --n-games 128 --eval-every 25000 --seed 3 \
      --out models/policy_v4big.pt) ;;
  pp)           # 玩家偏好頭（排程 3 萬步、取第 5,000 步），再對兩池正式題算棋力似然 pp
    $PY pipeline/train_playerpol.py --name pp_a --trunk rank_trunk/models/policy_v4big_last.pt --steps 30000 --stop-at 5000
    for p in public2 private2; do
      $PY pipeline/playerpol_score.py --head runs/pp_a/head.pt --pool $p --mode real
    done ;;
  submit)       # 最終上傳檔：public2 = U1 + 大型編碼器 + 檢索 + pp；private2 = U1 + 檢索 + pp；原測試集見 old
    $PY pipeline/predict.py --split public2 --ckpts runs/u1_public2/last.pt runs/u1big_public2/last.pt \
      --fusion configs/fusion_pool_pp.json --tta 4 --extra pp=runs/src_pp_real_public2.npz:pp --out submissions/public2.csv
    $PY pipeline/predict.py --split private2 --ckpts runs/u1_private2/last.pt \
      --fusion configs/fusion_pool_pp.json --tta 4 --extra pp=runs/src_pp_real_private2.npz:pp --out submissions/private2.csv
    $PY pipeline/make_submission.py --dir submissions ;;
  submit_ens2)  # （參考）Public 0.857 的版本：兩池都用 U1 兩個種子平均 + pp
    mkdir -p submissions_ens2
    for p in public2 private2; do
      $PY pipeline/predict.py --split $p --ckpts runs/u1_$p/last.pt runs/u1s2_$p/last.pt --fusion configs/fusion_pool_pp.json \
        --tta 4 --extra pp=runs/src_pp_real_$p.npz:pp --out submissions_ens2/$p.csv
    done
    cp submissions/public.csv submissions/private.csv submissions_ens2/
    $PY pipeline/make_submission.py --dir submissions_ens2 ;;
  selfcheck)    # 候選池自我驗證（每位候選 8 盤當候選、留 1–2 盤當查詢）→ 調融合權重；報告圖表用的分數已存於 scores/selfcheck/
    for p in public2 private2; do
      $PY pipeline/make_pool_split.py --store cand_$p --out runs/poolsplit_$p.json
      $PY pipeline/train.py --name ftpool_$p --fold -1 --init runs/final/last.pt --pseudo runs/poolsplit_$p.json \
        --steps 20000 --lr 1e-4 --warmup 500 --black-p 0.5 --opening-drop-p 0.2 --pool-boost 10
      $PY pipeline/pool_selfcheck.py --ckpts runs/ftpool_$p/last.pt --stores cand_$p --fusion configs/fusion_pool.json --dump runs/src_ftpool_a
      $PY pipeline/playerpol_score.py --head runs/pp_a/head.pt --pool $p --mode selfcheck
    done
    $PY pipeline/tune_fusion_pool.py runs/src_ftpool_a_cand_public2.npz runs/src_ftpool_a_cand_private2.npz ;;
  *)
    echo "階段：prepare | features | release | policy | base | old | pool | policy_fold0 | big | trunk | pp | submit | submit_ens2 | selfcheck"
    exit 1 ;;
esac
