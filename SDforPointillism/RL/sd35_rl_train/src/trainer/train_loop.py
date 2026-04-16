from __future__ import annotations

import concurrent.futures as cf
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..config import TrainConfig
from ..data.prompt_dataset import PromptDataset, extract_slot_dict
from ..data.manifest import RolloutManifestWriter, build_manifest_record, default_manifest_paths
from ..distributed import init_distributed
from ..history.recorder import HistoryRecorder, default_history_path
from ..history.schema import TrainHistoryRow
from ..models.old_policy import OldPolicyManager
from ..models.sd35_policy import build_sd35_policy
from ..reward.reward_client import RewardComputer, RewardRequest, build_reward_clients
from ..reward.aggregator import RewardWeights
from ..rollout.generator import RolloutGenerator
from ..rollout.storage import build_rollout_paths, train_step_dir, trajectory_dir
from ..trainer.advantage import group_normalize_advantages
from ..trainer.accumulators import iter_micro_batches
from ..trainer.rl_loss import compute_losses_for_sample
from ..trainer.checkpoint import save_checkpoint, load_checkpoint, prune_checkpoints
from ..utils.logger import setup_logging
from ..utils.seed import set_global_seed
from ..utils.io import CsvWriter
from ..eval.evaluator import run_evaluation


def _make_seeds(*, base_seed: int, step: int, prompt_index: int, group_size: int) -> List[int]:
    # deterministic seeds per (step, prompt_index)
    g = torch.Generator(device="cpu").manual_seed(int(base_seed) + 1_000_003 * int(step) + 97 * int(prompt_index))
    return [int(torch.randint(0, 2**31 - 1, (1,), generator=g).item()) for _ in range(int(group_size))]


def _load_traj(path: str) -> tuple[List[torch.Tensor], List[torch.Tensor]]:
    obj = torch.load(path, map_location="cpu")
    latents = obj["latents"]
    timesteps = obj["timesteps"]
    if not isinstance(latents, list) or not isinstance(timesteps, list):
        raise ValueError("bad trajectory file format")
    return latents, timesteps


def run_training(cfg: TrainConfig) -> None:
    dist = init_distributed(
        mixed_precision=str(cfg.mixed_precision),
        ddp=bool(cfg.ddp),
        grad_accum_steps=int(cfg.grad_accum_steps),
    )
    logger = setup_logging(log_dir=cfg.output_path / "logs", rank=dist.rank)

    if dist.is_main_process:
        logger.info("Starting training")
    set_global_seed(int(cfg.seed) + 1_000_003 * int(dist.rank))

    dataset = PromptDataset.from_path(cfg.train_prompts_path)
    if len(dataset) == 0:
        raise RuntimeError("empty training dataset")

    # model + optimizer
    policy = build_sd35_policy(cfg, device=dist.device)
    trainable_params = [p for p in policy.peft_transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(cfg.learning_rate),
        weight_decay=float(cfg.weight_decay),
    )
    scheduler = None

    # accelerator prepare (wrap DDP + AMP)
    policy.peft_transformer, optimizer = dist.accelerator.prepare(policy.peft_transformer, optimizer)
    # IMPORTANT:
    # - Accelerate may wrap the PEFT transformer in DistributedDataParallel.
    # - Diffusers pipeline expects a real transformer module with attributes like `.config`.
    #   Therefore we set pipeline.transformer to the unwrapped module for rollout/inference,
    #   while keeping the wrapped module for training forward/backward.
    policy.pipe.transformer = dist.accelerator.unwrap_model(policy.peft_transformer)
    # refresh trainable param handles (for clip_grad_norm_)
    trainable_params = [p for p in policy.peft_transformer.parameters() if p.requires_grad]

    # old policy
    old_mgr = OldPolicyManager(update_interval=int(cfg.old_policy_update_interval), offload_to_cpu=bool(cfg.offload_old_policy))
    old_mgr.init_from_new(policy.peft_transformer, step=0)

    # reward clients
    reward_clients, cache_store = build_reward_clients(cfg)
    reward_comp = RewardComputer(
        reward_clients,
        weights=RewardWeights(
            w_slot=float(cfg.reward_w_slot),
            w_clip=float(cfg.reward_w_clip),
            w_style=float(cfg.reward_w_style),
            w_artifact=float(cfg.reward_w_artifact),
        ),
        max_concurrency=int(cfg.reward_max_concurrency),
    )

    rollout_paths = build_rollout_paths(cfg.output_path)
    rollout_gen = RolloutGenerator(cfg, policy=policy, device=dist.device)
    manifest_paths = default_manifest_paths(cfg.output_path)

    # resume
    global_step = 0
    epoch = 0
    data_cursor = 0
    best_mean_total_reward = -1e9
    best_checkpoint = ""
    if str(cfg.resume_from or "").strip():
        st = load_checkpoint(
            cfg,
            checkpoint_path=Path(cfg.resume_from),
            policy=policy,
            optimizer=optimizer,
            scheduler=scheduler,
            old_policy=old_mgr,
        )
        global_step = int(st.step)
        epoch = int(st.epoch)
        data_cursor = int(st.data_cursor)
        best_mean_total_reward = float(st.best_mean_total_reward)
        best_checkpoint = str(st.best_checkpoint)

    # writers (main process only)
    history = HistoryRecorder(default_history_path(cfg.output_path)) if dist.is_main_process else None
    manifest_w = RolloutManifestWriter(manifest_paths.train_rollout_jsonl) if dist.is_main_process else None
    reward_csv = None
    if dist.is_main_process:
        reward_csv = CsvWriter(
            cfg.output_path / "reward_csv" / "train_rewards.csv",
            fieldnames=[
                "opt_step",
                "epoch",
                "prompt_id",
                "prompt",
                "seed",
                "image_path",
                "slot",
                "clip",
                "style",
                "artifact",
                "total_reward",
                "valid_sample",
                "invalid_reason",
                "advantage",
                "rollout_guidance_scale",
                "num_inference_steps",
                "height",
                "width",
                "scheduler",
            ],
        )

    def _fmt_sec(sec: float) -> str:
        sec = max(0.0, float(sec))
        h = int(sec // 3600)
        m = int((sec % 3600) // 60)
        s = int(sec % 60)
        if h > 0:
            return f"{h:d}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"

    # step-internal progress logging (rank0, throttled)
    step_progress_every = float(getattr(cfg, "step_progress_log_every_sec", 10.0) or 0.0)
    _last_step_progress_log_t = 0.0

    def _step_log(msg: str) -> None:
        """Important step-stage log (rank0, not throttled)."""
        if dist.is_main_process:
            logger.info(msg)

    def _maybe_step_log(msg: str) -> None:
        nonlocal _last_step_progress_log_t
        if (not dist.is_main_process) or step_progress_every <= 0:
            return
        now = time.perf_counter()
        if (now - _last_step_progress_log_t) >= step_progress_every:
            _last_step_progress_log_t = now
            logger.info(msg)

    t0 = time.perf_counter()
    bs = int(cfg.train_batch_size)
    world = int(dist.world_size)
    global_bs = max(1, bs * max(1, world))  # prompts per "global batch" across all ranks
    grad_accum = max(1, int(cfg.grad_accum_steps))
    global_batches_per_epoch = len(dataset) // global_bs  # drop_last, strict sharding
    total_global_batches = int(cfg.num_epochs) * int(global_batches_per_epoch)
    total_optimizer_steps = total_global_batches // grad_accum  # floor: unmatched remainder is dropped

    # progress / timing (rank0)
    accum_rollout_sec = 0.0
    accum_wait_sec = 0.0
    accum_train_sec = 0.0
    opt_window_start = time.perf_counter()
    ema_opt_step_sec: Optional[float] = None
    global_batch_count = 0  # counts global batches (per-rank loop iterations), not optimizer steps

    if dist.is_main_process:
        logger.info(
            "Progress setup: "
            f"world={world} train_batch_size(per-rank prompts)={bs} => global_batch_size(prompts)={global_bs}, "
            f"group_size(images/prompt)={int(cfg.group_size)}, grad_accum_steps={grad_accum}, "
            f"global_batches/epoch={global_batches_per_epoch}, optimizer_steps(total)~{total_optimizer_steps}"
        )

    # ---- window accumulators (aggregate across grad_accum_steps) ----
    # Keep these as tensors so we can all-reduce across ranks if DDP is enabled.
    def _z() -> torch.Tensor:
        return torch.zeros((), device=dist.device, dtype=torch.float32)

    win_valid = _z()
    win_invalid = _z()
    win_retry = _z()

    win_slot_sum, win_slot_cnt = _z(), _z()
    win_clip_sum, win_clip_cnt = _z(), _z()
    win_style_sum, win_style_cnt = _z(), _z()
    win_art_sum, win_art_cnt = _z(), _z()
    win_total_sum, win_total_cnt = _z(), _z()
    win_adv_sum, win_adv_cnt = _z(), _z()

    win_pol_loss_sum, win_pol_loss_cnt = _z(), _z()
    win_kl_sum, win_kl_cnt = _z(), _z()
    win_loss_sum, win_loss_cnt = _z(), _z()
    win_ratio_sum, win_ratio_cnt = _z(), _z()
    win_abs_ratio1_sum, win_abs_ratio1_cnt = _z(), _z()
    win_logp_diff_sum, win_logp_diff_cnt = _z(), _z()
    win_abs_logp_diff_sum, win_abs_logp_diff_cnt = _z(), _z()

    win_prompt_ids: List[str] = []

    # training loop
    while epoch < int(cfg.num_epochs):
        # stable shuffle per epoch
        order = list(range(len(dataset)))
        rng = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 10_000 * int(epoch))
        order = [order[i] for i in torch.randperm(len(order), generator=rng).tolist()]

        # DDP sharding rule:
        # - A "global batch" is (world_size * train_batch_size) prompts.
        # - Rank r consumes its slice: [cursor + r*bs, cursor + (r+1)*bs)
        # - Drop remainder if not enough prompts for all ranks (prevents rank-skew & DDP hangs).
        # (bs/world/global_bs already computed above for progress; recompute here defensively)
        bs = int(cfg.train_batch_size)
        world = int(dist.world_size)
        global_bs = max(1, bs * max(1, world))

        while (data_cursor + global_bs) <= len(order):
            global_batch_count += 1
            step_wall0 = time.perf_counter()
            start = int(data_cursor) + int(dist.rank) * bs
            end = start + bs
            batch_indices = order[start:end]
            # advance global cursor by a full global batch (consumed across all ranks)
            data_cursor += global_bs

            batch = [dataset[i] for i in batch_indices]
            if dist.is_main_process:
                win_prompt_ids.extend([x.prompt_id for x in batch])

            # rollout using old policy
            cur_new_lora = policy.lora_state_dict_cpu()
            old_lora = old_mgr.snapshot.lora_state if old_mgr.snapshot is not None else cur_new_lora
            policy.load_lora_state(old_lora)

            step_img_dir = train_step_dir(rollout_paths, global_step)
            step_traj_dir = trajectory_dir(rollout_paths, global_step, split="train")

            t_rollout0 = time.perf_counter()
            _step_log(
                f"Step {int(global_step)}: rollout start (rank0 view) prompts={len(batch)} group_size={int(cfg.group_size)}"
            )
            # Each group: (PromptItem, group_samples, reward_futures)
            all_groups: list[tuple[Any, list[Any], list[cf.Future]]] = []
            for bi, item in enumerate(batch):
                _maybe_step_log(
                    f"Step {int(global_step)}: rollout prompt {int(bi)+1}/{len(batch)} id={item.prompt_id}"
                )
                seeds = _make_seeds(base_seed=int(cfg.seed), step=global_step, prompt_index=int(bi), group_size=int(cfg.group_size))
                group_samples = rollout_gen.generate_group(
                    prompt_id=item.prompt_id,
                    prompt=item.prompt,
                    seeds=seeds,
                    out_dir=step_img_dir,
                    traj_dir=step_traj_dir,
                )
                # Submit reward immediately so it can overlap with subsequent rollout.
                slot_dict = extract_slot_dict(item.metadata)
                reqs = [RewardRequest(raw_caption=item.prompt, image_path=s.image_path, slot_dict=slot_dict) for s in group_samples]
                futs = reward_comp.submit_requests(reqs)
                all_groups.append((item, group_samples, futs))
            t_rollout1 = time.perf_counter()
            accum_rollout_sec += (t_rollout1 - t_rollout0)
            _step_log(f"Step {int(global_step)}: rollout done (took {t_rollout1 - t_rollout0:.2f}s)")

            # restore new policy before training
            policy.load_lora_state(cur_new_lora)

            # reward + advantage + loss
            valid_count_total = 0
            invalid_count_total = 0
            retry_count_total = 0
            slot_sum = 0.0
            clip_sum = 0.0
            style_sum = 0.0
            art_sum = 0.0
            total_sum = 0.0
            reward_cnt = 0

            adv_sum = 0.0
            adv_cnt = 0

            pol_loss_sum = 0.0
            kl_sum = 0.0
            loss_sum = 0.0
            loss_cnt = 0

            t_rt0 = time.perf_counter()
            wait_sec = 0.0
            with dist.accelerator.accumulate(policy.peft_transformer):
                pending = list(all_groups)
                total_reward_futs = sum(len(_f) for _it, _s, _f in pending) if pending else 0
                _step_log(f"Step {int(global_step)}: reward/train start (reward_futures={int(total_reward_futs)})")
                nonfinite_skipped = 0
                nonfinite_logged = 0
                while pending:
                    progressed = False
                    for idx in range(len(pending) - 1, -1, -1):
                        item, group_samples, futs = pending[idx]
                        # Wait-free check: if this group reward is ready, process it now.
                        if not all(f.done() for f in futs):
                            continue

                        rr_list = [f.result() for f in futs]
                        totals: List[Optional[float]] = [rr.total for rr in rr_list]
                        for rr in rr_list:
                            retry_count_total += int(rr.retry_count)

                        adv_res = group_normalize_advantages(totals)

                    # manifest write (append)
                        if dist.is_main_process and manifest_w is not None:
                            for s, rr, adv in zip(group_samples, rr_list, adv_res.advantages):
                                gen_meta = dict(s.metadata)
                                rollout_sur = {
                                    "trajectory_path": s.trajectory_path,
                                }
                                rec = build_manifest_record(
                                    prompt_id=s.prompt_id,
                                    prompt=s.prompt,
                                    seed=s.seed,
                                    image_path=s.image_path,
                                    slot=rr.slot,
                                    clip=rr.clip,
                                    style=rr.style,
                                    artifact=rr.artifact,
                                    total_reward=rr.total,
                                    valid_sample=bool(rr.valid_sample),
                                    invalid_reason=str(rr.invalid_reason),
                                    advantage=adv,
                                    generation=gen_meta,
                                    rollout_surrogate=rollout_sur,
                                )
                                manifest_w.write(rec)
                                if reward_csv is not None:
                                    reward_csv.write(
                                        {
                                            "opt_step": int(global_step),
                                            "epoch": int(epoch),
                                            "prompt_id": str(s.prompt_id),
                                            "prompt": str(s.prompt),
                                            "seed": int(s.seed),
                                            "image_path": str(s.image_path),
                                            "slot": rr.slot,
                                            "clip": rr.clip,
                                            "style": rr.style,
                                            "artifact": rr.artifact,
                                            "total_reward": rr.total,
                                            "valid_sample": bool(rr.valid_sample),
                                            "invalid_reason": str(rr.invalid_reason or ""),
                                            "advantage": adv,
                                            "rollout_guidance_scale": float(gen_meta.get("guidance_scale", 0.0) or 0.0),
                                            "num_inference_steps": int(gen_meta.get("num_inference_steps", 0) or 0),
                                            "height": int(gen_meta.get("height", 0) or 0),
                                            "width": int(gen_meta.get("width", 0) or 0),
                                            "scheduler": str(gen_meta.get("scheduler", "")),
                                        }
                                    )

                    # stats for history (count valid/invalid; aggregate reward means on valid samples)
                        for rr in rr_list:
                            if rr.valid_sample:
                                valid_count_total += 1
                                slot_sum += float(rr.slot)
                                clip_sum += float(rr.clip)
                                style_sum += float(rr.style)
                                art_sum += float(rr.artifact)
                                total_sum += float(rr.total)
                                reward_cnt += 1
                            else:
                                invalid_count_total += 1

                    # training update (skip group if valid<2)
                        if not adv_res.skipped:
                            train_samples = []
                            for s, rr, adv in zip(group_samples, rr_list, adv_res.advantages):
                                if (not rr.valid_sample) or (adv is None):
                                    # not used for training; free in-memory traj early
                                    if hasattr(s, "latents_traj"):
                                        s.latents_traj = None
                                    if hasattr(s, "timesteps"):
                                        s.timesteps = None
                                    continue
                                train_samples.append((s, rr, float(adv)))

                            # group 内按 micro_batch_size 分批 backward（显存友好）
                            mb = max(1, int(cfg.micro_batch_size))
                            total_micro = (len(train_samples) + mb - 1) // mb if train_samples else 0
                            micro_idx = 0
                            total_train_samples = len(train_samples)
                            done_train_samples = 0
                            for micro in iter_micro_batches(train_samples, int(cfg.micro_batch_size)):
                                if not micro:
                                    continue
                                micro_idx += 1
                                _maybe_step_log(
                                    f"Step {int(global_step)}: train micro {int(micro_idx)}/{int(total_micro)} "
                                    f"(group_prompt={item.prompt_id}, samples={len(micro)})"
                                )
                                micro_loss = torch.zeros((), device=dist.device, dtype=torch.float32)
                                micro_terms = 0
                                for s, rr, adv in micro:
                                    done_train_samples += 1
                                    _maybe_step_log(
                                        f"Step {int(global_step)}: train sample {int(done_train_samples)}/{int(total_train_samples)} "
                                        f"(group_prompt={item.prompt_id})"
                                    )
                                    adv_sum += float(adv)
                                    adv_cnt += 1

                                    latents = getattr(s, "latents_traj", None)
                                    timesteps = getattr(s, "timesteps", None)
                                    if not latents or not timesteps:
                                        latents, timesteps = _load_traj(s.trajectory_path)

                                    try:
                                        out = compute_losses_for_sample(
                                            policy,
                                            prompt=item.prompt,
                                            latents_traj=latents,
                                            timesteps=timesteps,
                                            guidance_scale=float(getattr(cfg, "train_gs", float(cfg.guidance_scale))),
                                            old_lora_state=old_lora,
                                            advantage=float(adv),
                                            clip_eps=float(cfg.clip_eps),
                                            beta_kl=float(cfg.beta_kl),
                                            log_surrogate_sigma=float(cfg.log_surrogate_sigma),
                                        )
                                    except Exception as e:
                                        nonfinite_skipped += 1
                                        # Avoid log spam: only print a few per step on rank0.
                                        if dist.is_main_process and nonfinite_logged < 5:
                                            nonfinite_logged += 1
                                            logger.warning(
                                                "Skip non-finite loss sample: "
                                                f"step={int(global_step)} prompt_id={item.prompt_id} seed={getattr(s, 'seed', None)} "
                                                f"traj={getattr(s, 'trajectory_path', '')} err={type(e).__name__}:{e}"
                                            )
                                        # free in-memory traj early
                                        if hasattr(s, "latents_traj"):
                                            s.latents_traj = None
                                        if hasattr(s, "timesteps"):
                                            s.timesteps = None
                                        continue

                                    micro_loss = micro_loss + out.total_loss.float()
                                    micro_terms += 1

                                    pol_loss_sum += float(out.policy_loss.detach().cpu())
                                    kl_sum += float(out.kl_loss.detach().cpu())
                                    loss_sum += float(out.total_loss.detach().cpu())
                                    loss_cnt += 1

                                    r = float(out.ratio.detach().cpu())
                                    win_ratio_sum = win_ratio_sum + torch.tensor(r, device=dist.device)
                                    win_ratio_cnt = win_ratio_cnt + torch.tensor(1.0, device=dist.device)
                                    win_abs_ratio1_sum = win_abs_ratio1_sum + torch.tensor(abs(r - 1.0), device=dist.device)
                                    win_abs_ratio1_cnt = win_abs_ratio1_cnt + torch.tensor(1.0, device=dist.device)

                                    ld = float((out.logp_new - out.logp_old).detach().cpu())
                                    win_logp_diff_sum = win_logp_diff_sum + torch.tensor(ld, device=dist.device)
                                    win_logp_diff_cnt = win_logp_diff_cnt + torch.tensor(1.0, device=dist.device)
                                    win_abs_logp_diff_sum = win_abs_logp_diff_sum + torch.tensor(abs(ld), device=dist.device)
                                    win_abs_logp_diff_cnt = win_abs_logp_diff_cnt + torch.tensor(1.0, device=dist.device)

                                    # free in-memory traj as soon as it's consumed
                                    if hasattr(s, "latents_traj"):
                                        s.latents_traj = None
                                    if hasattr(s, "timesteps"):
                                        s.timesteps = None

                                if micro_terms > 0:
                                    dist.accelerator.backward(micro_loss / float(micro_terms))

                        # remove processed group
                        pending.pop(idx)
                        progressed = True

                    if not progressed:
                        # Block until at least one reward task completes, so we can keep GPU busy ASAP.
                        all_futs: list[cf.Future] = []
                        for _item, _samples, _futs in pending:
                            all_futs.extend(_futs)
                        if all_futs:
                            done = sum(1 for f in all_futs if f.done())
                            _maybe_step_log(
                                f"Step {int(global_step)}: reward pending {int(done)}/{int(len(all_futs))} done; waiting..."
                            )
                            tw0 = time.perf_counter()
                            cf.wait(all_futs, return_when=cf.FIRST_COMPLETED)
                            wait_sec += (time.perf_counter() - tw0)

                if dist.accelerator.sync_gradients:
                    if float(cfg.max_grad_norm) > 0:
                        gn = dist.accelerator.clip_grad_norm_(trainable_params, float(cfg.max_grad_norm))
                        # If grad norm is non-finite, skip this optimizer step to avoid corrupting weights.
                        try:
                            if isinstance(gn, torch.Tensor) and (not torch.isfinite(gn).all()):
                                if dist.is_main_process:
                                    logger.warning(f"Non-finite grad_norm; skipping optimizer.step() at step={int(global_step)}")
                                optimizer.zero_grad(set_to_none=True)
                                # still proceed; accumulate window stats will reflect missing loss terms
                                continue
                        except Exception:
                            pass
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            t_rt1 = time.perf_counter()
            accum_wait_sec += float(wait_sec)
            accum_train_sec += float((t_rt1 - t_rt0) - wait_sec)
            _step_log(
                f"Step {int(global_step)}: reward/train done (took {t_rt1 - t_rt0:.2f}s, wait_reward={wait_sec:.2f}s)"
            )
            step_wall1 = time.perf_counter()
            _step_log(
                "Step timing: "
                f"step={int(global_step)} total={step_wall1 - step_wall0:.2f}s | "
                f"rollout={t_rollout1 - t_rollout0:.2f}s | "
                f"reward+train={t_rt1 - t_rt0:.2f}s (wait_reward={wait_sec:.2f}s, train_compute={(t_rt1 - t_rt0) - wait_sec:.2f}s)"
            )

            # accumulate into window (one window = grad_accum_steps global batches)
            win_valid = win_valid + torch.tensor(float(valid_count_total), device=dist.device)
            win_invalid = win_invalid + torch.tensor(float(invalid_count_total), device=dist.device)
            win_retry = win_retry + torch.tensor(float(retry_count_total), device=dist.device)

            win_slot_sum = win_slot_sum + torch.tensor(float(slot_sum), device=dist.device)
            win_clip_sum = win_clip_sum + torch.tensor(float(clip_sum), device=dist.device)
            win_style_sum = win_style_sum + torch.tensor(float(style_sum), device=dist.device)
            win_art_sum = win_art_sum + torch.tensor(float(art_sum), device=dist.device)
            win_total_sum = win_total_sum + torch.tensor(float(total_sum), device=dist.device)
            win_slot_cnt = win_slot_cnt + torch.tensor(float(reward_cnt), device=dist.device)
            win_clip_cnt = win_clip_cnt + torch.tensor(float(reward_cnt), device=dist.device)
            win_style_cnt = win_style_cnt + torch.tensor(float(reward_cnt), device=dist.device)
            win_art_cnt = win_art_cnt + torch.tensor(float(reward_cnt), device=dist.device)
            win_total_cnt = win_total_cnt + torch.tensor(float(reward_cnt), device=dist.device)

            win_adv_sum = win_adv_sum + torch.tensor(float(adv_sum), device=dist.device)
            win_adv_cnt = win_adv_cnt + torch.tensor(float(adv_cnt), device=dist.device)

            win_pol_loss_sum = win_pol_loss_sum + torch.tensor(float(pol_loss_sum), device=dist.device)
            win_pol_loss_cnt = win_pol_loss_cnt + torch.tensor(float(loss_cnt), device=dist.device)
            win_kl_sum = win_kl_sum + torch.tensor(float(kl_sum), device=dist.device)
            win_kl_cnt = win_kl_cnt + torch.tensor(float(loss_cnt), device=dist.device)
            win_loss_sum = win_loss_sum + torch.tensor(float(loss_sum), device=dist.device)
            win_loss_cnt = win_loss_cnt + torch.tensor(float(loss_cnt), device=dist.device)

            # update old policy snapshot
            if dist.accelerator.sync_gradients:
                global_step += 1
                old_mgr.maybe_refresh(policy.peft_transformer, step=global_step)

                # history
                # Reduce window stats across ranks, then write once per optimizer step (main process only).
                # NOTE: reduce() is collective; call on all ranks.
                red_valid = dist.reduce(win_valid, reduction="sum")
                red_invalid = dist.reduce(win_invalid, reduction="sum")
                red_retry = dist.reduce(win_retry, reduction="sum")

                red_slot_sum = dist.reduce(win_slot_sum, reduction="sum")
                red_clip_sum = dist.reduce(win_clip_sum, reduction="sum")
                red_style_sum = dist.reduce(win_style_sum, reduction="sum")
                red_art_sum = dist.reduce(win_art_sum, reduction="sum")
                red_total_sum = dist.reduce(win_total_sum, reduction="sum")
                red_reward_cnt = dist.reduce(win_total_cnt, reduction="sum")

                red_adv_sum = dist.reduce(win_adv_sum, reduction="sum")
                red_adv_cnt = dist.reduce(win_adv_cnt, reduction="sum")

                red_pol_sum = dist.reduce(win_pol_loss_sum, reduction="sum")
                red_pol_cnt = dist.reduce(win_pol_loss_cnt, reduction="sum")
                red_kl_sum = dist.reduce(win_kl_sum, reduction="sum")
                red_kl_cnt = dist.reduce(win_kl_cnt, reduction="sum")
                red_loss_sum = dist.reduce(win_loss_sum, reduction="sum")
                red_loss_cnt = dist.reduce(win_loss_cnt, reduction="sum")
                red_ratio_sum = dist.reduce(win_ratio_sum, reduction="sum")
                red_ratio_cnt = dist.reduce(win_ratio_cnt, reduction="sum")
                red_abs_ratio1_sum = dist.reduce(win_abs_ratio1_sum, reduction="sum")
                red_abs_ratio1_cnt = dist.reduce(win_abs_ratio1_cnt, reduction="sum")
                red_logp_diff_sum = dist.reduce(win_logp_diff_sum, reduction="sum")
                red_logp_diff_cnt = dist.reduce(win_logp_diff_cnt, reduction="sum")
                red_abs_logp_diff_sum = dist.reduce(win_abs_logp_diff_sum, reduction="sum")
                red_abs_logp_diff_cnt = dist.reduce(win_abs_logp_diff_cnt, reduction="sum")

                if dist.is_main_process and history is not None:
                    elapsed = time.perf_counter() - t0
                    rc = float(red_reward_cnt.item())
                    ac = float(red_adv_cnt.item())
                    plc = float(red_pol_cnt.item())
                    klc = float(red_kl_cnt.item())
                    tlc = float(red_loss_cnt.item())
                    rrc = float(red_ratio_cnt.item())
                    ldc = float(red_logp_diff_cnt.item())
                    row = TrainHistoryRow(
                        step=int(global_step),
                        epoch=int(epoch),
                        prompt_ids=list(win_prompt_ids) if win_prompt_ids else None,
                        valid_sample_count=int(red_valid.item()),
                        invalid_sample_count=int(red_invalid.item()),
                        mean_slot=(float(red_slot_sum.item()) / rc) if rc > 0 else None,
                        mean_clip=(float(red_clip_sum.item()) / rc) if rc > 0 else None,
                        mean_style=(float(red_style_sum.item()) / rc) if rc > 0 else None,
                        mean_artifact=(float(red_art_sum.item()) / rc) if rc > 0 else None,
                        mean_total_reward=(float(red_total_sum.item()) / rc) if rc > 0 else None,
                        mean_advantage=(float(red_adv_sum.item()) / ac) if ac > 0 else None,
                        policy_loss=(float(red_pol_sum.item()) / plc) if plc > 0 else None,
                        kl_loss=(float(red_kl_sum.item()) / klc) if klc > 0 else None,
                        total_loss=(float(red_loss_sum.item()) / tlc) if tlc > 0 else None,
                        mean_ratio=(float(red_ratio_sum.item()) / rrc) if rrc > 0 else None,
                        mean_abs_ratio_minus1=(float(red_abs_ratio1_sum.item()) / float(red_abs_ratio1_cnt.item()))
                        if float(red_abs_ratio1_cnt.item()) > 0
                        else None,
                        mean_logp_diff=(float(red_logp_diff_sum.item()) / ldc) if ldc > 0 else None,
                        mean_abs_logp_diff=(float(red_abs_logp_diff_sum.item()) / float(red_abs_logp_diff_cnt.item()))
                        if float(red_abs_logp_diff_cnt.item()) > 0
                        else None,
                        lr=float(optimizer.param_groups[0]["lr"]) if optimizer.param_groups else None,
                        elapsed_sec=float(elapsed),
                        retry_count=int(red_retry.item()),
                    )
                    history.record(row)

                    # ---- progress / timing log (rank0) ----
                    log_every = max(1, int(getattr(cfg, "log_every_steps", 10)))
                    if (int(global_step) % log_every) == 0:
                        now = time.perf_counter()
                        opt_step_sec = now - opt_window_start
                        opt_window_start = now

                        # EMA for smoother ETA
                        if ema_opt_step_sec is None:
                            ema_opt_step_sec = opt_step_sec
                        else:
                            ema_opt_step_sec = 0.9 * float(ema_opt_step_sec) + 0.1 * float(opt_step_sec)

                        # throughput: samples here means generated rollout images
                        samples_per_opt_step = int(global_bs) * int(cfg.group_size) * int(grad_accum)
                        sps = (samples_per_opt_step / opt_step_sec) if opt_step_sec > 1e-6 else 0.0

                        remaining = max(0, int(total_optimizer_steps) - int(global_step))
                        eta_sec = float(ema_opt_step_sec) * float(remaining) if ema_opt_step_sec is not None else 0.0

                        logger.info(
                            "Progress: "
                            f"opt_step={int(global_step)}/{int(total_optimizer_steps)} "
                            f"(epoch={int(epoch)+1}/{int(cfg.num_epochs)}), "
                            f"elapsed={_fmt_sec(elapsed)} eta={_fmt_sec(eta_sec)} | "
                            f"opt_step_sec={opt_step_sec:.2f} s, "
                            f"rollout={accum_rollout_sec:.2f} s, "
                            f"wait_reward={accum_wait_sec:.2f} s, "
                            f"train={accum_train_sec:.2f} s | "
                            f"samples/opt_step={samples_per_opt_step} ({sps:.2f} samples/s), "
                            f"mean_total_reward={row.mean_total_reward}"
                        )

                # reset window accumulators (all ranks)
                win_valid = _z()
                win_invalid = _z()
                win_retry = _z()
                win_slot_sum, win_slot_cnt = _z(), _z()
                win_clip_sum, win_clip_cnt = _z(), _z()
                win_style_sum, win_style_cnt = _z(), _z()
                win_art_sum, win_art_cnt = _z(), _z()
                win_total_sum, win_total_cnt = _z(), _z()
                win_adv_sum, win_adv_cnt = _z(), _z()
                win_pol_loss_sum, win_pol_loss_cnt = _z(), _z()
                win_kl_sum, win_kl_cnt = _z(), _z()
                win_loss_sum, win_loss_cnt = _z(), _z()
                win_ratio_sum, win_ratio_cnt = _z(), _z()
                win_abs_ratio1_sum, win_abs_ratio1_cnt = _z(), _z()
                win_logp_diff_sum, win_logp_diff_cnt = _z(), _z()
                win_abs_logp_diff_sum, win_abs_logp_diff_cnt = _z(), _z()
                if dist.is_main_process:
                    win_prompt_ids = []
                    # reset timing accumulators for next optimizer step window
                    accum_rollout_sec = 0.0
                    accum_wait_sec = 0.0
                    accum_train_sec = 0.0

                # checkpoint save (main process only)
                if dist.is_main_process and (global_step % int(cfg.save_every_steps) == 0):
                    tsave0 = time.perf_counter()
                    ckpt = save_checkpoint(
                        cfg,
                        step=global_step,
                        epoch=epoch,
                        data_cursor=data_cursor,
                        policy=policy,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        old_policy=old_mgr,
                        best_mean_total_reward=best_mean_total_reward,
                        best_checkpoint=best_checkpoint,
                    )
                    tsave1 = time.perf_counter()
                    logger.info(f"Saved checkpoint: {ckpt} (took {tsave1 - tsave0:.2f}s)")
                    prune_checkpoints(cfg.output_path, keep=int(cfg.max_checkpoints_to_keep))

                    # periodic eval
                    if int(cfg.eval_every_steps) > 0 and (global_step % int(cfg.eval_every_steps) == 0):
                        cfg.checkpoint_path = str(ckpt)
                        teval0 = time.perf_counter()
                        run_evaluation(cfg)
                        teval1 = time.perf_counter()
                        logger.info(f"Eval done for step {int(global_step)} (took {teval1 - teval0:.2f}s)")
                        # update best
                        eval_summary = cfg.eval_dir / f"eval_step_{int(global_step):06d}.json"
                        if eval_summary.exists():
                            j = json.loads(eval_summary.read_text(encoding="utf-8"))
                            score = j.get("mean_total_reward")
                            if score is not None:
                                score = float(score)
                                if (score > best_mean_total_reward) or (
                                    score == best_mean_total_reward and (not best_checkpoint)
                                ):
                                    best_mean_total_reward = score
                                    best_checkpoint = str(ckpt)
                                    (cfg.output_path / "best_checkpoint.txt").write_text(
                                        str(best_checkpoint), encoding="utf-8"
                                    )
                                    (cfg.output_path / "best_score.txt").write_text(
                                        str(best_mean_total_reward), encoding="utf-8"
                                    )
                                    logger.info(f"New best checkpoint: {best_checkpoint} score={best_mean_total_reward}")

            # epoch boundary
            if data_cursor >= len(order):
                break

        epoch += 1
        data_cursor = 0

    # final checkpoint
    if dist.is_main_process:
        tfin0 = time.perf_counter()
        ckpt = save_checkpoint(
            cfg,
            step=global_step,
            epoch=epoch,
            data_cursor=data_cursor,
            policy=policy,
            optimizer=optimizer,
            scheduler=scheduler,
            old_policy=old_mgr,
            best_mean_total_reward=best_mean_total_reward,
            best_checkpoint=best_checkpoint,
        )
        tfin1 = time.perf_counter()
        logger.info(f"Saved final checkpoint: {ckpt} (took {tfin1 - tfin0:.2f}s)")
        logger.info(f"Training finished: opt_steps={int(global_step)} elapsed={_fmt_sec(time.perf_counter() - t0)}")

    if history is not None:
        history.close()
    if manifest_w is not None:
        manifest_w.close()
    if reward_csv is not None:
        try:
            reward_csv.close()
        except Exception:
            pass
    if cache_store is not None:
        cache_store.close()
    # shutdown reward threadpool
    try:
        reward_comp.close()
    except Exception:
        pass

