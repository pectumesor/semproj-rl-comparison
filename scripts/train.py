"""
Training script for the whole ablation

"""
import os
import sys
import copy
import subprocess
import re
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

import warnings
import hydra
from omegaconf import DictConfig, OmegaConf, open_dict
import wandb

from utils import (create_ppo_agent, evaluate_model_on_metrics,
save_video, create_buffer, create_algorithm, create_environment, seed_metric_summary,
evaluate_transfer, transfer_cfg, training_range)
from envs import (NavigationEnv, FrameStackWrapper, compute_num_rays, compute_proprio_dim)
from utils.rollout_video import FPS, record
from utils.metrics import evaluate_goal_latencies


import torch
import numpy as np

device = torch.device( "mps" if torch.backends.mps.is_available() 
                      else "cuda" if torch.cuda.is_available()
                      else "cpu" )

device = "cpu"

print(f"My device: {device}")

def variant_name(cfg: DictConfig):
    """
    Every setting the experiments (E0-E4) vary besides the architecture, so two configs of the
    same sweep never write their seeds into the same folder.
    """
    info = cfg.env.information
    depth = len(cfg.backbone.backbone_hidden_sizes)
    recurrent = cfg.backbone.name != "mlp"
    lc_grad = cfg.head.auxiliary_head.get("loop_closure_grad", "full")
    enc = cfg.observation.get("distance_encoding", None)
    return (
        f"colour:{cfg.env.colour_mode}_goal:{cfg.env.goal_mode}_"
        f"ginfo:{info.goal_info}_pinfo:{info.position_info}_ggrid:{info.goal_grid}_"
        f"fov:{cfg.env.fov}_act:{cfg.env.action_type}"
        + (f"{cfg.env.discrete_actions}" if cfg.env.action_type == "discrete" else "")
        # How the continuous policy keeps to the action bounds; only when not clip, so earlier folders keep their names
        + (f"-{ {'bound_loss': 'bl', 'tanh': 'tanh', 'beta': 'beta', 'capg': 'capg'}[cfg.head.action_bound]}"
           if cfg.env.action_type == "continuous" and cfg.head.get("action_bound", "clip") != "clip" else "")
        + f"_cpen:{cfg.env.collision_penalty}_gamma:{cfg.env.gamma}_ep:{cfg.algorithm.max_steps}_"
        f"mask:{'-'.join(map(str, cfg.observation.masked_channels)) or 'none'}_"
        f"width:{cfg.backbone.backbone_hidden_sizes[-1]}_lr:{cfg.algorithm.lr}"
        + (f"_aux:{cfg.head.auxiliary_head.depth_coeff}-{cfg.head.auxiliary_head.loop_closure_coeff}"
           # Loop closure routing inside the aux value, so e4_promotion's matched reference (aux off) drops it
           # with the coefficients. Only when not full, so earlier aux folders keep their names
           + (f"-{lc_grad}" if lc_grad != "full" else "")
           # Loop closure thresholds, only when not E4's 20 / 40, so earlier aux folders keep their names.
           # Short: an E8 LSTM's name with loop closure is ~255 bytes already
           + (f"-e{cfg.head.auxiliary_head.eta1:g}-{cfg.head.auxiliary_head.eta2:g}"
              if (cfg.head.auxiliary_head.eta1, cfg.head.auxiliary_head.eta2) != (20.0, 40.0) else "")
           if cfg.head.auxiliary_head.enabled else "")
        # Only when they differ from the default, so the folders of earlier sweeps keep their names
        + (f"_depth:{depth}" if depth != 2 else "")
        + (f"_layers:{cfg.backbone.lstm_num_layers}" if recurrent and cfg.backbone.lstm_num_layers != 2 else "")
        + (f"_jshape:{cfg.env.junction_shaping}" if cfg.env.get("junction_shaping", 0.0) != 0.0 else "")
        # Told the cue every N steps, 0 = never (slot reserved). Short: with the goal slots the name nears 255 bytes
        + (f"_cue:{info.cue_interval if info.cue_info == 'every' else 0}" if info.get("cue_info", "none") != "none" else "")
        # Random telling phase; abbreviated, an LSTM's E3T name is already ~245 bytes
        + ("_ph:rnd" if info.get("cue_phase", "start") == "random" else "")
        + ("_modact:True" if cfg.module_output_activation else "")
        # Fixed sensor range (E6 transfer), in world units
        + (f"_range:{cfg.env.max_range:g}" if cfg.env.get("range_type") == "fixed" else "")
        # Several goals per episode (E8): respawn / new_goal, and the goal event slot (its own switch, see base_env.yaml)
        + (f"_og:{cfg.env.on_goal}" if cfg.env.get("on_goal", "end") != "end" else "")
        + ("_gev" if info.get("goal_event_slot", False) else "")
        # Several objects fetched in turn (E9): how many, and the target colour slot
        + (f"_obj:{cfg.env.objects.count}" if cfg.env.get("objects", {}).get("count", 0) else "")
        + ("_tgt" if info.get("target_slot", False) and cfg.env.get("objects", {}).get("count", 0) else "")
        # Distance encoding (E5): sin8 / rff8s4 / lin8
        + (f"_denc:{ {'sinusoid': 'sin', 'rff': 'rff', 'linear': 'lin'}[enc.kind]}{enc.bands}"
           + (f"s{enc.sigma:g}" if enc.kind == "rff" else "") if enc is not None and enc.kind != "none" else "")
        # Minibatch sizes set the number of updates per iteration: envs for a recurrent backbone (default 64),
        # samples for the MLP (default 256)
        + (f"_mb:{cfg.algorithm.minibatch_size}" if recurrent and cfg.algorithm.minibatch_size != 64 else "")
        + (f"_bs:{cfg.algorithm.mini_batch_size}" if not recurrent and cfg.algorithm.mini_batch_size != 256 else "")
        + fix_name(cfg)
    )

def fix_name(cfg: DictConfig) -> str:
    """
    LSTM training fixes (reports/E8 LSTM training failure.md) as one short token, since an LSTM's E8 name is already
    ~244 bytes: _fx: + o (weight_init orthogonal) + s (backbone.obs_skip) + c / i (backbone.layer_norm cell / input)
    + a (backbone.separate_critic) + v (algorithm.value_norm), e.g. _fx:osc. Empty without any, so earlier folders
    keep their names
    """
    recurrent = cfg.backbone.name != "mlp"
    letters = (("o" if cfg.get("weight_init", "default") == "orthogonal" else "")
               + ("s" if recurrent and cfg.backbone.get("obs_skip", False) else "")
               + ({"none": "", "cell": "c", "input": "i"}[cfg.backbone.get("layer_norm", "none")] if recurrent else "")
               + ("a" if recurrent and cfg.backbone.get("separate_critic", False) else "")
               + ("v" if cfg.algorithm.get("value_norm", False) else ""))
    return f"_fx:{letters}" if letters else ""

def run_room(cfg: DictConfig):
    """
    Room folder of a run under <storage>/{models,eval_metrics}/<timestamp>/: the room's name, or for a run that
    trains on env.room_set the set's, e.g. rooms/procgen/train_*.json -> set-procgen-train_N
    """
    room_set = cfg.env.get("room_set", None)
    if room_set:
        return f"set-{Path(room_set).parent.name}-{Path(room_set).stem.replace('*', 'N')}"
    return Path(cfg.env.room_path).stem

def run_names(cfg: DictConfig):
    """
    (architecture_name, storage_name) of a run. The storage name is the folder of its seeds under
    <storage>/{models,eval_metrics}/<timestamp>/<room>/, so other scripts (e.g. e2_diagnostics.py) can find them.
    """
    frame_stack = cfg.observation.frame_stack.enabled
    architecture_name = (
        f"encoder:{cfg.observation.name}_backbone:{cfg.backbone.name}_"
        f"frame_stack:{frame_stack}"
        + (f"{cfg.observation.frame_stack.size}" if frame_stack else "")
        + f"_grid_cell:{cfg.observation.grid_cell.enabled}_"
        f"auxiliary_head:{cfg.head.auxiliary_head.enabled}"
    )

    # The BPTT window and the env/observation variant aren't part of the architecture name,
    # but a sweep over them must not write every config's seeds into the same folder
    recurrent = cfg.backbone.name != "mlp"
    storage_name = (architecture_name + (f"_bptt:{cfg.backbone.bptt_window_size}" if recurrent else "")
                    + "_" + variant_name(cfg))
    # It is one folder name: past 255 bytes the run only fails when it first writes there. Only names over the
    # limit get the short keys (e4_promotion.STORAGE_ALIASES), so every earlier folder keeps its name
    if len(storage_name.encode()) > 255:
        storage_name = storage_name.replace("_grid_cell:", "_gc:", 1).replace("_auxiliary_head:", "_ah:", 1)
    # Then frame_stack (fs) and the loop closure routing in the aux value (backbone -> bb): an E8 LSTM's name with
    # loop closure is 270 bytes
    if len(storage_name.encode()) > 255:
        storage_name = re.sub(r"(_aux:[^_]*)-backbone", r"\1-bb", storage_name.replace("_frame_stack:", "_fs:", 1))
    # Then the values continuous (cont) and next_object (nobj): an E9 LSTM's name with loop closure is 266 bytes.
    # The name parsers map them back (e4_promotion.STORAGE_VALUE_ALIASES)
    if len(storage_name.encode()) > 255:
        storage_name = (storage_name.replace("_act:continuous", "_act:cont", 1)
                        .replace("_og:next_object", "_og:nobj", 1))
    # Then discrete<N> (disc<N>) and room_local (rloc): an E8 LSTM's name with the separate critic, loop closure and
    # discrete actions is 256 bytes, 260 with room_local colour and depth masked
    if len(storage_name.encode()) > 255:
        storage_name = (storage_name.replace("_act:discrete", "_act:disc", 1)
                        .replace("_colour:room_local", "_colour:rloc", 1))
    # Then the keys ginfo (gi) and pinfo (pi): an E9 LSTM's name with the separate critic, loop closure and discrete
    # actions is 259 bytes
    if len(storage_name.encode()) > 255:
        storage_name = storage_name.replace("_ginfo:", "_gi:", 1).replace("_pinfo:", "_pi:", 1)
    if len(storage_name.encode()) > 255:
        raise ValueError(f"Storage name is {len(storage_name.encode())} bytes, the limit is 255: {storage_name}")
    return architecture_name, storage_name

@hydra.main( config_path="../configs", config_name="base", version_base=None)
def main(cfg: DictConfig):

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # The proprio vector grows by the information slots (goal / position / goal grid code),
    # resolve it once here so the agent, buffers and env all agree on its size
    with open_dict(cfg):
        cfg.env.proprio_dim = compute_proprio_dim(cfg)

    frame_stack = cfg.observation.frame_stack.enabled
    grid_cell = cfg.observation.grid_cell.enabled
    auxiliary_head = cfg.head.auxiliary_head.enabled

    if auxiliary_head and cfg.head.auxiliary_head.depth_coeff > 0 and 3 not in cfg.observation.masked_channels:
        warnings.warn("Depth aux loss is on but ray channel 3 (distance) is still a policy input, so the depth head "
                      "regresses its own input. Set observation.masked_channels=[3]")

    architecture_name, storage_name = run_names(cfg)
    room = run_room(cfg)

    # storage_name in the config links the W&B run to its metric folder (scripts/log_metrics_to_wandb.py)
    run_config = OmegaConf.to_container(cfg, resolve=True)
    run_config.update({"architecture_name": architecture_name, "variant_name": variant_name(cfg),
                       "storage_name": storage_name, "room_name": room})

    init_kwargs = dict(entity=cfg.wandb.entity, project=cfg.wandb.project, config=run_config,
                        group=cfg.wandb.group, name=f"{room}_{cfg.observation.name}_{cfg.backbone.name}_{cfg.algorithm.name}_seed_{cfg.seed}",
                        tags=[f"backbone:{cfg.backbone.name}", f"encoder:{cfg.observation.name}",f"algorithm:{cfg.algorithm.name}",
                              f"frame_stack:{frame_stack}", f"grid_cell:{grid_cell}",
                              f"auxiliary_head:{auxiliary_head}", f"room:{cfg.env.room_path}",
                              f"loop_closure_grad:{cfg.head.auxiliary_head.get('loop_closure_grad', 'full')}",
                              f"colour:{cfg.env.colour_mode}", f"goal:{cfg.env.goal_mode}",
                              f"goal_info:{cfg.env.information.goal_info}",
                              f"position_info:{cfg.env.information.position_info}",
                              f"cue_info:{cfg.env.information.get('cue_info', 'none')}",
                              f"cue_phase:{cfg.env.information.get('cue_phase', 'start')}",
                              f"fov:{cfg.env.fov}", f"action:{cfg.env.action_type}",
                              f"action_bound:{cfg.head.get('action_bound', 'clip')}",
                              f"weight_init:{cfg.get('weight_init', 'default')}",
                              f"obs_skip:{cfg.backbone.get('obs_skip', False)}",
                              f"layer_norm:{cfg.backbone.get('layer_norm', 'none')}",
                              f"separate_critic:{cfg.backbone.get('separate_critic', False)}",
                              f"value_norm:{cfg.algorithm.get('value_norm', False)}",
                              f"room_set:{cfg.env.get('room_set', None)}",
                              f"distance_encoding:{OmegaConf.select(cfg, 'observation.distance_encoding.kind', default='none')}"],
                        sync_tensorboard=True, reinit=True)
    try:
        if cfg.wandb.mode == "online":
            wandb.login()
        run = wandb.init(mode=cfg.wandb.mode, **init_kwargs)
    except Exception as error:
        # A failed W&B setup must not cost the run: train and write the metric files without logging
        print(f"[W&B] init failed, training without W&B: {error!r}")
        run = wandb.init(mode="disabled", **init_kwargs)

    # Google Cloud runs log offline (the gcloud scripts set WANDB_MODE=offline, WANDB_LIVE_SYNC=1): upload this
    # run while it trains, one sync per run, so runs started later are never missed
    live_sync = None
    if run.settings.mode == "offline" and os.environ.get("WANDB_LIVE_SYNC"):
        live_sync = subprocess.Popen([sys.executable, "-m", "wandb", "beta", "sync", "--live", "--yes",
                                      str(Path(run.dir).parent)])

    with run:

        sweep_storage = Path(cfg.storage)
        run_dir = sweep_storage / "models" / str(cfg.timestamp) / room / storage_name / f"seed_{cfg.seed}"
        metrics_dir = sweep_storage / "eval_metrics" / str(cfg.timestamp) / room / storage_name / f"seed_{cfg.seed}"

        num_rays = compute_num_rays(cfg.env.fov, cfg.env.ray_density)
        ray_dim = np.array([cfg.env.ray_encoding, num_rays])

        agent = create_ppo_agent(ray_dim= ray_dim, cfg=cfg).to(device)

        env      = create_environment(cfg=cfg, agent=agent, num_rays=num_rays, ray_dim=ray_dim,
                                      num_envs=cfg.env.num_envs, device=device)
        eval_env = create_environment(cfg=cfg, agent=agent, num_rays=num_rays, ray_dim=ray_dim,
                                      num_envs=cfg.env.num_eval_envs, device=device)

        buffer = create_buffer(backbone_type=cfg.backbone.name, algorithm_name=cfg.algorithm.name,
                               ray_dim=ray_dim, proprio_dim=cfg.env.proprio_dim,
                               device=device, cfg=cfg)

        algorithm = create_algorithm(cfg=cfg, algorithm_name=cfg.algorithm.name, backbone_type=cfg.backbone.name,
                                     buffer=buffer, device=device, env=env, eval_env=eval_env, agent=agent)

        algorithm.train(run_dir=run_dir)

        # Learning curve + budget-padded AUC, for offline aggregation (rliable) next to the other metrics
        metrics_dir.mkdir(parents=True, exist_ok=True)
        if algorithm.auc is not None:
            np.save(metrics_dir / "auc.npy", np.array([algorithm.auc]))
            np.save(metrics_dir / "success_curve.npy", algorithm.eval_success_curve)

        agent.load_model(run_dir / f"best.pt", device, algorithm.optimizer)
        agent.eval()

        # A run on several layouts (env.room_set) draws its video and scores its final metrics in room_path alone,
        # with the training sensor: the navmesh behind SPL and DTW is one room's
        final_cfg = cfg
        multi_goal = cfg.env.get("on_goal", "end") != "end"
        if cfg.env.get("room_set", None):
            final_cfg = transfer_cfg(cfg, cfg.env.room_path, training_range(cfg))
        elif multi_goal:
            # CR, SPL, DTW and the video score one goal per episode (E8), comparable with single-goal runs; the
            # goal event slot stays allocated, at 0 (transfer_cfg does the same for room_set runs and transfer)
            final_cfg = copy.deepcopy(cfg)
            with open_dict(final_cfg):
                final_cfg.env.on_goal = "end"
        if final_cfg is not cfg:
            env = create_environment(cfg=final_cfg, agent=agent, num_rays=num_rays, ray_dim=ray_dim,
                                     num_envs=cfg.env.num_envs, device=device)

        # --- Rollout + video ---
        # Whole deterministic episodes of best.pt (one per cue in the twin rooms, else 3), drawn from the env state
        # with rays, trail and outcome (utils/rollout_video.py, the same renderer as the report's rollouts)
        render_env = create_environment(cfg=final_cfg, agent=agent, num_rays=num_rays,
                                        ray_dim=ray_dim, num_envs=1, device=device)
        title = (f"{room} - {cfg.observation.name}+{cfg.backbone.name}"
                 + (f" FS{cfg.observation.frame_stack.size}" if frame_stack else "") + f" - seed {cfg.seed}")
        frames, outcomes = record(agent, render_env, str(ROOT_DIR / cfg.env.room_path), cfg.backbone.name != "mlp", title)
        custom_video_path = run_dir / "videos" / f"rollout.mp4"
        save_video(frames, custom_video_path, fps=FPS)

        wandb.log({
                        f"Rollout": wandb.Video(str(custom_video_path), format="mp4", caption="; ".join(outcomes))
                    })
          
        # Evaluate metrics on a fixed starting and ending goal when the goal is fixed (one start/goal pair,
        # as before). With per-episode goals the starts stay random too, and every episode is scored
        # against the shortest path of its own start/goal pair
        if cfg.env.goal_mode == "fixed":
            env.unwrapped.random_pos_flag = False

        evaluate_model_on_metrics(agent=agent, env=env,
                                        episodes=cfg.env.completion_rate_eps,
                                        nr_runs=cfg.env.mean_of_means_runs,
                                        json_path=cfg.env.room_path,
                                        storage_path=metrics_dir,
                                        backbone_type=cfg.backbone.name)

        # Final results on the run itself (AUC, CR, SPL, nDTW, ...), so runs can be compared in the W&B table.
        # In the summary, not logged: one value per run would plot as a dot at the step the run happened to end
        wandb.run.summary.update(seed_metric_summary(metrics_dir))

        # E8: latency of every trial in the training layouts with several goals per episode, as trained, once as is
        # and once with the memory wiped at every goal (same episodes)
        if multi_goal:
            latency_env = create_environment(cfg=cfg, agent=agent, num_rays=num_rays, ray_dim=ray_dim,
                                             num_envs=cfg.env.completion_rate_eps * cfg.env.mean_of_means_runs,
                                             device=device)
            wandb.run.summary.update(evaluate_goal_latencies(agent, latency_env, metrics_dir, cfg.backbone.name))

        # Zero-shot transfer (E6): best.pt in rooms it never trained in, with its training sensor
        if OmegaConf.select(cfg, "env.transfer.rooms", default=None):
            transfer = evaluate_transfer(agent, cfg, list(cfg.env.transfer.rooms), metrics_dir / "transfer",
                                         recurrent=cfg.backbone.name != "mlp", num_rays=num_rays, ray_dim=ray_dim,
                                         max_steps=cfg.env.transfer.max_steps, device=device)
            wandb.run.summary.update({f"Transfer/{target} {key}": value for target, (cr, spl) in transfer.items()
                                      for key, value in (("CR", cr), ("SPL", spl))})

    if live_sync is not None:
        # The sync ends after uploading the finished run; a stuck upload must not hold the job (wandb sync redoes it)
        try:
            live_sync.wait(timeout=600)
        except subprocess.TimeoutExpired:
            live_sync.terminate()
            print("[W&B] live sync still running 10 min after the run ended, stopped it")

if __name__ == "__main__":
    main()
