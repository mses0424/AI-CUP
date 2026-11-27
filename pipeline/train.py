"""訓練棋局編碼器。

開放集驗證（玩家完全沒看過，估泛化能力）：
    CUDA_VISIBLE_DEVICES=1 python pipeline/train.py --name fold0 --fold 0
閉集微調（把候選玩家的棋局加入訓練，模擬比賽後期可以做的事）：
    python pipeline/train.py --name fold0_ft --fold 0 --add-gallery --init runs/fold0/best.pt --steps 30000 --lr 1e-4
最終基底模型（全部訓練玩家）：
    python pipeline/train.py --name final --fold -1
單一候選池微調（官方規定 Public / Private 候選池不得混用，每池各訓練一個）：
    python pipeline/train.py --name ft_public --fold -1 --extra-stores cand_public --pseudo runs/pseudo_public.json \\
        --init runs/final/last.pt --steps 30000 --lr 1e-4
"""
import os as _os, sys as _sys  # 讓 pipeline/ 內的程式能 import 專案根目錄的 gostyle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from gostyle.data import EpisodicDataset
from gostyle.model import GoStyleEncoder, ModelConfig, SubCenterArcFace, config_dict, episode_loss
from gostyle.policy import to_device
from gostyle.scoring import embed_problem, neural_scores, problem_from_tasks, report
from gostyle.store import canonical_players, concat_stores, load_store
from gostyle.tasks import build_tasks, build_tasks_v2


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--fold", type=int, default=0, help="保留給驗證的 fold；-1 表示全部用於訓練")
    ap.add_argument("--extra-stores", nargs="*", default=[], help="額外帶標籤資料，如 cand_public")
    ap.add_argument("--add-gallery", action="store_true", help="把驗證候選庫也加入訓練（模擬閉集微調）")
    ap.add_argument("--pseudo", nargs="*", default=[], help="predict.py --pseudo-out 產生的檔案")
    ap.add_argument("--group-prefix", default=None,
                    help="名稱以此開頭的「玩家」是測試題的查詢組（同題各盤同一人，但不知是誰）：只進 episode 損失、不進分類頭，2 盤以上即可取樣")
    ap.add_argument("--init", default=None, help="載入模型權重，分類頭依玩家代號對齊")
    ap.add_argument("--resume", action="store_true")

    ap.add_argument("--steps", type=int, default=120000)
    ap.add_argument("--players", type=int, default=40)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=4)

    ap.add_argument("--arc-weight", type=float, default=0.5)
    ap.add_argument("--rank-weight", type=float, default=0.1)
    ap.add_argument("--black-p", type=float, default=0.8)
    ap.add_argument("--pool-boost", type=float, default=1.0,
                    help="不在訓練集的玩家（候選池、偽標籤）的取樣權重倍數；候選每人只有 8–10 盤，不放大幾乎抽不到")
    ap.add_argument("--same-rank-p", type=float, default=0.5)
    ap.add_argument("--clip", type=float, default=5.0, help="梯度裁剪上限")
    ap.add_argument("--min-scale", type=float, default=0.0, help="episode loss 的溫度下限（大模型曾因溫度塌到 2 而發散）")
    ap.add_argument("--hard-p", type=float, default=0.0, help="批次改由彼此最像的玩家組成的機率（依載入模型的分類頭）")
    ap.add_argument("--hard-m", type=int, default=100, help="每位玩家的相似玩家名單長度")
    ap.add_argument("--batch-d4-p", type=float, default=0.5)
    ap.add_argument("--opening-drop-p", type=float, default=0.5)

    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--emb-dim", type=int, default=512)
    ap.add_argument("--max-len", type=int, default=240)
    ap.add_argument("--grad-ckpt", action="store_true")

    ap.add_argument("--eval-v2", action="store_true", help="驗證用新增測試集題型（較難，舊題型分數已飽和）")
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    return ap.parse_args()


def load_training_data(args):
    """合併所有帶標籤資料，回傳 store、可用棋局遮罩、整數標籤、玩家清單與驗證題。"""
    base = load_store(os.path.join(args.processed, "train"))
    stores = [base] + [load_store(os.path.join(args.processed, n)) for n in args.extra_stores]
    tasks = None
    if args.fold >= 0:
        if args.eval_v2:  # 新增測試集題型：候選每人 10 盤、查詢 1/2/3/5 盤、黑白混合
            hd = np.load(os.path.join(args.processed, "train", "hd.npy"))
            tasks = build_tasks_v2(base, args.fold, hd)
        else:
            tasks = build_tasks(base, args.fold)

    store = concat_stores(stores)
    player = store.player.astype(object).copy()
    usable = np.ones(len(store), bool)
    if tasks is not None:
        usable[np.isin(store.player, tasks["players"])] = False
        if args.add_gallery:
            usable[tasks["gallery"].ravel()] = True

    # 偽標籤來自測試題時，要把該 store 接到最後；訓練集本身的模擬題則直接改寫玩家
    for path in args.pseudo:
        with open(path) as f:
            pseudo = json.load(f)
        if pseudo["store"] == "train":
            games = np.array(pseudo["games"], np.int64)
            usable[games] = True
            player[games] = np.array(pseudo["players"], dtype=object)
        else:
            extra = load_store(os.path.join(args.processed, pseudo["store"]))
            extra_player = np.full(len(extra), "", dtype=object)
            extra_player[pseudo["games"]] = pseudo["players"]
            store = concat_stores([store, extra])
            player = np.concatenate([player, extra_player])
            usable = np.concatenate([usable, extra_player != ""])

    names, labels = np.unique(canonical_players(player[usable].astype(str)), return_inverse=True)
    full_labels = np.full(len(store), -1, np.int64)
    full_labels[usable] = labels
    print(f"訓練棋局 {usable.sum()} / {len(store)}，玩家 {len(names)}")
    return store, usable, full_labels, names, base, tasks


def lr_at(step, args):
    if step < args.warmup:
        return args.lr * step / args.warmup
    t = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t)))


def evaluate(model, problem, device):
    """同時看完整棋局與遮掉前 50 手的分數。後者是與檢索分支互補的程度。"""
    sizes = [len(q) for q in problem.q_games]
    out = {}
    for tag, skip in (("full", 0),) if getattr(problem, "v2", False) else (("full", 0), ("noopen", 50)):
        gal, qemb = embed_problem(model, problem, skip=skip, device=device)
        sample = gal[:, 0]  # 每位候選取一盤；接近 1 代表向量塌縮，分數已不可信
        out[f"{tag}_cos"] = ((sample @ sample.T).sum().item() - len(sample)) / (len(sample) * (len(sample) - 1))
        s = neural_scores(gal, qemb, sizes, device=device)
        for k, v in s.items():
            total, parts = report(v, problem.answers, sizes)
            out[f"{tag}_{k}"] = total
            out[f"{tag}_{k}_q5"] = parts[5]
    model.train()
    return out


def main():
    args = get_args()
    run_dir = os.path.join("runs", args.name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)
    torch.manual_seed(args.seed)
    device = "cuda"

    store, usable, labels, names, base, tasks = load_training_data(args)
    problem = problem_from_tasks(base, tasks) if tasks is not None else None
    if problem is not None and args.eval_v2:
        problem.v2 = True

    is_group = np.array([bool(args.group_prefix) and n.startswith(args.group_prefix) for n in names])
    group_labels = set(np.flatnonzero(is_group).tolist()) if is_group.any() else None
    if group_labels:
        print(f"查詢組 {len(group_labels)} 個（只進 episode 損失）")
    is_group_t = torch.as_tensor(is_group, device=device)
    cfg = ModelConfig(d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
                      dropout=args.dropout, emb_dim=args.emb_dim, max_len=args.max_len,
                      grad_ckpt=args.grad_ckpt)
    dataset = EpisodicDataset(store, usable, labels, len(names), args.players, args.games, args.max_len,
                              args.black_p, args.same_rank_p, args.batch_d4_p, args.opening_drop_p,
                              seed=args.seed, low_min_labels=group_labels)
    if args.pool_boost != 1.0:
        known = set(canonical_players(base.player).tolist())
        extra = np.array([names[l] not in known for l in dataset.player_label])
        dataset.weights[extra] *= args.pool_boost
        dataset.weights /= dataset.weights.sum()
        print(f"候選池玩家 {extra.sum()} 位，取樣權重 ×{args.pool_boost}，佔每批約 {dataset.weights[extra].sum():.2f}")
    print(f"可取樣玩家 {len(dataset.weights)}")
    loader = DataLoader(dataset, batch_size=None, num_workers=args.workers, persistent_workers=True,
                        prefetch_factor=2, pin_memory=True)

    model = GoStyleEncoder(cfg).to(device)
    head = SubCenterArcFace(len(names), cfg.emb_dim).to(device)
    log_scale = torch.nn.Parameter(torch.tensor(math.log(20.0), device=device))
    print(f"模型參數 {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    params = list(model.parameters()) + list(head.parameters()) + [log_scale]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    scaler = torch.amp.GradScaler("cuda")
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    start, best = 0, -1.0
    last_path = os.path.join(run_dir, "last.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        log_scale.data.copy_(ck["log_scale"])
        start, best = ck["step"], ck["best"]
        print(f"從 step {start} 接續")
    elif args.init:
        ck = torch.load(args.init, map_location=device, weights_only=False)
        sd = ck["ema"]
        t_old, t_new = sd["e_time.weight"].shape[0], cfg.max_len
        if t_old != t_new:  # 延長可看的手數：舊位置照抄，新增的位置先用最後一個位置的向量
            w = sd["e_time.weight"]
            sd["e_time.weight"] = torch.cat([w, w[-1:].expand(t_new - t_old, -1)]) if t_new > t_old else w[:t_new]
            print(f"時間位置向量 {t_old} → {t_new}")
        model.load_state_dict(sd)
        ema.load_state_dict(sd)
        index = {p: i for i, p in enumerate(ck["players"])}
        shared = [(i, index[p]) for i, p in enumerate(names) if p in index]
        if shared:
            new, old = map(list, zip(*shared))
            head.weight.data[new] = ck["head"]["weight"].to(device)[old]
        log_scale.data.copy_(ck["log_scale"])
        print(f"載入 {args.init}，分類頭對齊 {len(shared)}/{len(names)} 位玩家")
    if args.hard_p > 0:
        # 每位玩家的中心 = 分類頭子中心平均；只用載入模型裡已有的玩家，其餘玩家不參與難批次的鄰居名單
        with torch.no_grad():
            c = F.normalize(F.normalize(head.weight.float(), dim=-1).mean(1), dim=-1)[torch.as_tensor(dataset.player_label, device=device)]
            sim = c @ c.T
            sim.fill_diagonal_(-2)
            nb = sim.topk(args.hard_m, dim=1).indices.cpu().numpy()
        dataset.neighbors, dataset.hard_p = nb, args.hard_p
        print(f"難分辨批次：機率 {args.hard_p}，每位玩家 {args.hard_m} 位相似玩家；鄰居平均 cos {sim.topk(args.hard_m, 1).values.mean().item():.3f}")

    def save(path, step):
        torch.save({"cfg": config_dict(cfg), "model": model.state_dict(), "ema": ema.state_dict(),
                    "head": head.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "log_scale": log_scale.data, "players": names.tolist(), "step": step,
                    "best": best}, path)

    model.train()
    log = open(os.path.join(run_dir, "log.jsonl"), "a")
    t0 = time.time()
    meters = {}
    bad = 0
    for step, batch in enumerate(loader, start + 1):
        batch = to_device(batch, device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)
        with torch.autocast("cuda", dtype=torch.float16):
            emb = model(batch)
            rank_ok = batch["rank"] >= 0
            loss_rank = F.cross_entropy(model.rank_head(emb[rank_ok] * 16), batch["rank"][rank_ok]) \
                if rank_ok.any() else emb.sum() * 0
        with torch.autocast("cuda", enabled=False):
            loss_ep = episode_loss(emb, args.players, args.games, log_scale)
            # 被 D4 變換的批次 label=-1，不進分類頭
            known = batch["label"] >= 0
            known = known & ~is_group_t[batch["label"].clamp(min=0)]
            margin_scale = min(1.0, step / (0.2 * args.steps))
            loss_arc = head(emb[known].float(), batch["label"][known], margin_scale) \
                if known.any() else emb.sum() * 0
        loss = loss_ep + args.arc_weight * loss_arc + args.rank_weight * loss_rank

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, args.clip)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

        with torch.no_grad():
            # 訓練初期用較小的 decay，否則 EMA 大半還是隨機初始權重
            decay = min(args.ema, step / (step + 10))
            for e, m in zip(ema.parameters(), model.parameters()):
                e.lerp_(m, 1 - decay)
            for e, m in zip(ema.buffers(), model.buffers()):
                e.copy_(m)

        if args.min_scale > 0:
            with torch.no_grad():
                log_scale.clamp_(min=math.log(args.min_scale))
        bad = 0 if torch.isfinite(loss) else bad + 1
        if bad >= 200:  # 連續 200 步非有限值 → 已發散，直接結束，避免白跑
            raise RuntimeError(f"step {step}：loss 連續 {bad} 步為 NaN/inf，訓練已發散")
        for k, v in (("loss", loss), ("ep", loss_ep), ("arc", loss_arc), ("rank", loss_rank)):
            meters[k] = meters.get(k, 0.0) + v.item()
        if step % args.log_every == 0:
            rec = {k: round(v / args.log_every, 4) for k, v in meters.items()}
            rec.update(step=step, scale=round(log_scale.exp().item(), 2),
                       speed=round((step - start) / (time.time() - t0), 3),
                       gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
            print(rec, flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            meters = {}
        if step % args.eval_every == 0 or step >= args.steps:
            save(last_path, step)
            if problem is not None:
                metrics = evaluate(ema, problem, device)
                score = max(metrics["full_mean"], metrics["full_kde"])
                print({"eval_step": step, **{k: round(v, 4) for k, v in metrics.items()}}, flush=True)
                log.write(json.dumps({"eval_step": step, **metrics}) + "\n")
                log.flush()
                if score > best:
                    best = score
                    save(os.path.join(run_dir, "best.pt"), step)
                elif score < best - 0.1:
                    raise RuntimeError(f"step {step}：驗證分數 {score:.4f} 比最佳 {best:.4f} 低超過 0.1，判定發散")
        if step >= args.steps:
            break
    print("訓練完成")


if __name__ == "__main__":
    main()
