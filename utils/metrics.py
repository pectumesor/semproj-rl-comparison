import warnings
from pathlib import Path

import numpy as np
import torch
from .geometry import path_length
import wandb
from utils import generate_reference_trajectory
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy.stats import norm, t
 
"""
Script with metric function to test the performance of trained policies

"""

def initial_recurrent_state(agent, num_envs, device):
    """Zero (hidden, cell) state of the agent's recurrent backbone (LSTM or GRU)."""
    num_layers = agent.backbone_model.num_layers
    # state_size: twice the backbone's when the critic has its own (backbone.separate_critic)
    hidden_size = getattr(agent, "state_size", agent.backbone_model.hidden_size)
    return (
            torch.zeros((num_layers, num_envs, hidden_size), dtype=torch.float, device=device),
            torch.zeros((num_layers, num_envs, hidden_size), dtype=torch.float, device=device)
            )

def extract_trajectory_recurrent(agent, env, nr_runs):

    obs, info = env.reset()
    lstm_state = initial_recurrent_state(agent, env.num_envs, env.device)
    # Episode-start flag fed to the LSTM on the *next* step: True for an env that
    # was just reset (terminated *or* truncated), so SimpleLSTM.forward zeroes its
    # hidden state instead of leaking it into the fresh episode.
    done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    max_len = env.unwrapped.max_steps + 1
    env_ids  = torch.arange(env.num_envs, device=env.device)
    step_idx = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    buffer   = torch.zeros(env.num_envs, max_len, 2, device=env.device)
    buffer[:, 0] = info["agent_pos"]

    trajectories, goals = [], []
    print("Extracting trajectories...")
    # Each iteration is one env step, so after a few horizons every env has finished several
    # episodes; a policy that still hasn't reached the goal by then is not going to
    cutoff = 0
    while len(trajectories) < nr_runs and cutoff < 3 * max_len:
        with torch.no_grad():
            action, lstm_state = agent.predict_action(obs, lstm_state, done)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated | truncated

        step_idx += 1
        buffer[env_ids, step_idx] = info["agent_pos"]

        if done.any():
            # Only goal-reaching episodes count; terminated also covers failures (wrong goal region)
            term_ids = info["success"].nonzero(as_tuple=True)[0]
            buffer[term_ids, step_idx[term_ids]] = env.unwrapped.goal_pos[term_ids]
            for i in term_ids.tolist():
                trajectories.append(buffer[i, :step_idx[i] + 1].cpu().numpy().copy())
                goals.append(env.unwrapped.goal_pos[i].cpu().numpy().copy())

            reset_ids = done.nonzero(as_tuple=True)[0]
            obs, info = env.reset(done=done)
            buffer[reset_ids]    = 0.0
            buffer[reset_ids, 0] = info["agent_pos"][reset_ids]
            step_idx[reset_ids]  = 0
        cutoff += 1

    nr_traj_found = min(len(trajectories), nr_runs) # will be == nr_runs if we succeed, otherwise less if cutt off

    return trajectories[:nr_traj_found], goals[:nr_traj_found], nr_traj_found

def extract_trajectory_mlp(agent, env, nr_runs):

    """
     Unroll the agent (vectorized across env.num_envs parallel envs) until
     nr_runs goal-reaching trajectories have been collected. An env that gets
     truncated before reaching the goal is reset and its trajectory discarded.
     Return nr_runs trajectories, each a (T_i, 2) numpy array, and the goal each one reached.
    """
    obs, info = env.reset()

    max_len = env.unwrapped.max_steps + 1
    env_ids  = torch.arange(env.num_envs, device=env.device)
    step_idx = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    buffer   = torch.zeros(env.num_envs, max_len, 2, device=env.device)
    buffer[:, 0] = info["agent_pos"]

    trajectories, goals = [], []
    print("Extracting trajectories...")
    # Each iteration is one env step, so after a few horizons every env has finished several
    # episodes; a policy that still hasn't reached the goal by then is not going to
    cutoff = 0
    while len(trajectories) < nr_runs and cutoff < 3 * max_len:
        with torch.no_grad():
            action = agent.predict_action(obs)
        obs, _, terminated, truncated, info = env.step(action)

        step_idx += 1
        buffer[env_ids, step_idx] = info["agent_pos"]

        reset_mask = terminated | truncated
        if reset_mask.any():
            # Only goal-reaching episodes count; terminated also covers failures (wrong goal region)
            term_ids = info["success"].nonzero(as_tuple=True)[0]
            buffer[term_ids, step_idx[term_ids]] = env.unwrapped.goal_pos[term_ids]
            for i in term_ids.tolist():
                trajectories.append(buffer[i, :step_idx[i] + 1].cpu().numpy().copy())
                goals.append(env.unwrapped.goal_pos[i].cpu().numpy().copy())

            reset_ids = reset_mask.nonzero(as_tuple=True)[0]
            obs, info = env.reset(done=reset_mask)
            buffer[reset_ids]    = 0.0
            buffer[reset_ids, 0] = info["agent_pos"][reset_ids]
            step_idx[reset_ids]  = 0
        cutoff+=1

    nr_traj_found = min(len(trajectories), nr_runs) # will be == nr_runs if we succeed, otherwise less if cutt off

    return trajectories[:nr_traj_found], goals[:nr_traj_found], nr_traj_found

def success_weighted_path_length(success, actual_lengths, starts, goals, json_path, references=None):
    """
    SPL (Anderson et al. 2018): mean over episodes of success * shortest / max(actual, shortest),
    with the shortest path from the navigation mesh between each episode's own start and goal
    (references: {episode: that path}, if already computed).
    """
    spl = np.zeros(len(success))
    for i in np.flatnonzero(success):
        reference = references[i] if references is not None \
            else generate_reference_trajectory(json_path, start=starts[i], end=goals[i], log=False)
        shortest = path_length(reference)
        spl[i] = shortest / max(actual_lengths[i], shortest, 1e-8)
    return float(spl.mean())

def score_episodes(trajectories, success, travelled, starts, goals, json_path, success_radius):
    """
    Every metric of one completion rate run, from its episodes: {"cr" [%], "spl", "dtw", "ndtw", "npl", "rev",
    "rev_all"}. CR and SPL over all episodes, DTW, nDTW, NPL and rev over the goal-reaching ones, rev_all over all.
    The episodes are the first `episodes` env slots, fixed before the rollout, so a long success counts as much as
    a quick one. A metric with no episode to score is NaN (dropped before saving, see evaluate_model_on_metrics).
    trajectories: (T_i + 1, 2) positions of each episode from the reset to the step it ended.
    """
    references, dtw, ndtw, npl = {}, [], [], []
    for i in np.flatnonzero(success):
        references[i] = generate_reference_trajectory(json_path, start=starts[i], end=goals[i], log=False)
        # Ends on the goal itself, as extract_trajectory_* does, so the path and its reference share both ends
        path = trajectories[i].copy()
        path[-1] = goals[i]
        distance = dynamic_time_warping(path, references[i])
        if distance >= 0:
            dtw.append(distance)
            ndtw.append(normalized_dynamic_time_warping(path, references[i], success_radius, distance))
        npl.append(normalized_path_length(path, references[i]))
    revisits = [np.array([revisited_path_fraction(path) for path in trajectories])]

    mean = lambda values: float(np.mean(values)) if len(values) > 0 else float("nan")
    return {"cr": success.mean() * 100,
            "spl": success_weighted_path_length(success, travelled, starts, goals, json_path, references),
            "dtw": mean(dtw), "ndtw": mean(ndtw), "npl": mean(npl),
            "rev": mean_revisits(revisits, [success]), "rev_all": mean_revisits(revisits)}

def completion_rate_recurrent(agent, env, episodes, json_path):

    """Recurrent counterpart of completion_rate_mlp, returns the same metrics (score_episodes)."""

    num_envs = env.num_envs
    success_all, lengths_all, starts_all, goals_all, trajectories = [], [], [], [], []
    counted = 0

    while counted < episodes:
        obs, info = env.reset()
        # Fresh hidden state per batch — a new set of episodes must not inherit
        # the LSTM state left over from the previous batch's final step.
        lstm_state = initial_recurrent_state(agent, num_envs, env.device)
        done    = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
        active  = torch.ones(num_envs, dtype=torch.bool, device=env.device)
        reached = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
        starts  = info["agent_pos"].clone()
        goals   = env.unwrapped.goal_pos.clone()
        prev_pos = starts.clone()
        travelled = torch.zeros(num_envs, device=env.device)
        # Every position of the batch, for the path of each episode up to the step it ended
        positions = [starts.clone()]
        steps = torch.zeros(num_envs, dtype=torch.long, device=env.device)

        # Only the first `take` envs are scored, so stop once those have finished
        take = min(num_envs, episodes - counted)
        while active[:take].any():
            with torch.no_grad():
                action, lstm_state = agent.predict_action(obs, lstm_state, done)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated | truncated

            travelled += torch.norm(info["agent_pos"] - prev_pos, dim=-1) * active
            prev_pos = info["agent_pos"].clone()
            positions.append(prev_pos)
            steps += active
            reached |= info["success"] & active
            active  &= ~done

        positions, steps = torch.stack(positions).cpu().numpy(), steps.cpu().numpy()      # (T + 1, E, 2), (E,)
        trajectories += [positions[:steps[i] + 1, i].copy() for i in range(take)]
        success_all.append(reached[:take].cpu().numpy())
        lengths_all.append(travelled[:take].cpu().numpy())
        starts_all.append(starts[:take].cpu().numpy())
        goals_all.append(goals[:take].cpu().numpy())
        counted += take

    return score_episodes(trajectories, np.concatenate(success_all), np.concatenate(lengths_all),
                          np.concatenate(starts_all), np.concatenate(goals_all), json_path, env.unwrapped.goal_radius)

def completion_rate_mlp(agent, env, episodes, json_path):

    """
    Return the episode completion rate of the trained policy in percentage and the other metrics of the same
    episodes (SPL, DTW, nDTW, NPL, revisited path fraction), as score_episodes' dict.
    Episodes are rolled out in parallel across env.num_envs; batches repeat until at least
    `episodes` episodes have been scored (the last batch is trimmed so exactly `episodes` count
    toward the rate).
    """

    num_envs = env.num_envs
    success_all, lengths_all, starts_all, goals_all, trajectories = [], [], [], [], []
    counted = 0

    while counted < episodes:
        obs, info = env.reset()
        active  = torch.ones(num_envs, dtype=torch.bool, device=env.device)
        reached = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
        starts  = info["agent_pos"].clone()
        goals   = env.unwrapped.goal_pos.clone()
        prev_pos = starts.clone()
        travelled = torch.zeros(num_envs, device=env.device)
        # Every position of the batch, for the path of each episode up to the step it ended
        positions = [starts.clone()]
        steps = torch.zeros(num_envs, dtype=torch.long, device=env.device)

        # Only the first `take` envs are scored, so stop once those have finished
        take = min(num_envs, episodes - counted)
        while active[:take].any():
            with torch.no_grad():
                action = agent.predict_action(obs)
            obs, _, terminated, truncated, info = env.step(action)

            travelled += torch.norm(info["agent_pos"] - prev_pos, dim=-1) * active
            prev_pos = info["agent_pos"].clone()
            positions.append(prev_pos)
            steps += active
            reached |= info["success"] & active
            active  &= ~(terminated | truncated)

        positions, steps = torch.stack(positions).cpu().numpy(), steps.cpu().numpy()      # (T + 1, E, 2), (E,)
        trajectories += [positions[:steps[i] + 1, i].copy() for i in range(take)]
        success_all.append(reached[:take].cpu().numpy())
        lengths_all.append(travelled[:take].cpu().numpy())
        starts_all.append(starts[:take].cpu().numpy())
        goals_all.append(goals[:take].cpu().numpy())
        counted += take

    return score_episodes(trajectories, np.concatenate(success_all), np.concatenate(lengths_all),
                          np.concatenate(starts_all), np.concatenate(goals_all), json_path, env.unwrapped.goal_radius)

GOAL_LATENCY_MAX_GOALS = 16   # trials kept per episode (E8), later goals are counted but not scored

@torch.no_grad()
def goal_latencies(agent, env, recurrent: bool, wipe_at_goal: bool = False, max_goals: int = GOAL_LATENCY_MAX_GOALS):
    """
    E8 (env.on_goal respawn / new_goal): normalised latency of every trial of env.num_envs episodes, one batch.

        ℓ_k = t_k * max_speed / d_k

    t_k the steps of trial k (from the episode start or goal k - 1 to goal k), d_k the navmesh shortest path from
    where trial k started to its goal, in that env's layout: 1 = a straight walk at full speed. Memory shows as
    ℓ_k falling with k (Mirowski et al. 2017's "Latency 1 : > 1").

    wipe_at_goal zeroes the recurrent state (or fills the frame stack with the newest frame) at every goal, so each
    trial starts without memory of the earlier ones: the same checkpoint on the same layouts, the causal check.
    Returns (latency (E, max_goals) with NaN where goal k wasn't reached, goals (E,) reached in the episode,
    seen (E, max_goals) and visible (E, max_goals)). With objects (E9), seen says the trial's target had been seen
    before it was drawn and visible that it was in view when drawn; without objects both are False.
    """
    base = env.unwrapped
    if base.on_goal == "end":
        raise ValueError("goal_latencies needs env.on_goal respawn or new_goal")
    num_envs, device = env.num_envs, env.device
    obs, _ = env.reset()
    state = initial_recurrent_state(agent, num_envs, device) if recurrent else None
    done = torch.zeros(num_envs, dtype=torch.bool, device=device)

    # Trial k of an env: where it started, its goal and its layout, and how many steps it took
    trial_start = base.agent_pos.clone()
    trial_goal  = base.goal_pos.clone()
    trial_step  = torch.zeros(num_envs, dtype=torch.long, device=device)
    trial_seen    = base.target_seen.clone()      # E9: the trial's target was seen before it was drawn
    trial_visible = base.target_visible.clone()   # E9: and in view when it was drawn
    goals = torch.zeros(num_envs, dtype=torch.long, device=device)
    trials = []   # (env, k, steps, start, goal, seen, visible)

    for step in range(1, base.max_steps + 1):
        if recurrent:
            action, state = agent.predict_action(obs, state, done)
        else:
            action = agent.predict_action(obs)
        obs, _, terminated, truncated, info = env.step(action)
        event = info["goal_event"].clone()
        done = terminated | truncated

        for i in event.nonzero(as_tuple=True)[0].tolist():
            if goals[i] < max_goals:
                trials.append((i, int(goals[i]), step - int(trial_step[i]),
                               trial_start[i].cpu().numpy().copy(), trial_goal[i].cpu().numpy().copy(),
                               bool(trial_seen[i]), bool(trial_visible[i])))
        goals += event.long()
        # The next trial starts where the env put the agent and the goal after the event
        trial_start[event] = base.agent_pos[event]
        trial_goal[event]  = base.goal_pos[event]
        trial_step[event]  = step
        trial_seen[event]    = base.target_seen[event]
        trial_visible[event] = base.target_visible[event]

        if wipe_at_goal:
            if recurrent:
                done = done | event   # read by the next predict_action as an episode start: the state is zeroed
            elif hasattr(env, "forget"):
                obs = env.forget(event)
        if done.all():
            break

    latency = np.full((num_envs, max_goals), np.nan)
    seen = np.zeros((num_envs, max_goals), dtype=bool)
    visible = np.zeros((num_envs, max_goals), dtype=bool)
    room_paths = [base.room_paths[int(k)] for k in base.room_idx.cpu().tolist()]
    for i, k, steps, start, goal, was_seen, was_visible in trials:
        shortest = path_length(generate_reference_trajectory(room_paths[i], start=start, end=goal, log=False))
        latency[i, k] = steps * base.max_speed / max(shortest, 1e-8)
        seen[i, k], visible[i, k] = was_seen, was_visible
    return latency, goals.cpu().numpy(), seen, visible

def latency_ratio(latency: np.ndarray) -> float:
    """
    Geometric mean over episodes with at least 2 goals of ℓ_1 / mean(ℓ_2, ...): > 1 when later trials are quicker
    than the first (memory), 1 when every trial is a fresh search. NaN without such an episode.
    """
    later = np.nanmean(latency[:, 1:], axis=1) if latency.shape[1] > 1 else np.full(len(latency), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = latency[:, 0] / later
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    return float(np.exp(np.log(ratio).mean())) if len(ratio) else float("nan")

def seen_latency_summary(latency: np.ndarray, seen: np.ndarray, visible: np.ndarray, name: str = "") -> dict:
    """
    E9: median latency of the trials whose target had been seen before it was drawn and of the unseen ones (the
    episode's first trial is always unseen), their ratio unseen / seen (> 1 when the agent uses what it saw), and the
    share of trials whose target was in view when drawn (a task that needs no memory has it near 1).
    """
    reached = np.isfinite(latency)
    lat_seen, lat_unseen = latency[reached & seen], latency[reached & ~seen]
    med_seen = float(np.median(lat_seen)) if len(lat_seen) else float("nan")
    med_unseen = float(np.median(lat_unseen)) if len(lat_unseen) else float("nan")
    return {f"Latency Seen{name}": med_seen, f"Latency Unseen{name}": med_unseen,
            f"Seen Latency Ratio{name}": med_unseen / med_seen if med_seen > 0 else float("nan"),
            f"Seen Trial Share{name}": float(seen[reached].mean()) if reached.any() else float("nan"),
            f"Visible at Draw Share{name}": float(visible[reached].mean()) if reached.any() else float("nan")}

def evaluate_goal_latencies(agent, env, storage_path, backbone_type) -> dict:
    """
    E8: goal_latencies of best.pt with and without wiping memory at every goal, on the same episodes (torch is
    reseeded before both, so starts, goals and layouts match). Saves lat_values.npy / lat_wiped_values.npy (E, K)
    and goals_values.npy / goals_wiped_values.npy (E,) to storage_path, returns the summary for W&B.
    """
    recurrent = backbone_type != "mlp"
    storage_path = Path(storage_path)
    storage_path.mkdir(parents=True, exist_ok=True)
    summary = {}
    seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
    for suffix, wipe in (("", False), ("_wiped", True)):
        torch.manual_seed(seed)
        latency, goals, seen, visible = goal_latencies(agent, env, recurrent, wipe_at_goal=wipe)
        np.save(storage_path / f"lat{suffix}_values.npy", latency)
        np.save(storage_path / f"goals{suffix}_values.npy", goals)
        name = " (wiped)" if wipe else ""
        summary[f"Goals per Episode{name}"] = float(goals.mean())
        summary[f"Latency Ratio{name}"] = latency_ratio(latency)
        if env.unwrapped.num_objects:
            # E9: targets seen before they were drawn against unseen ones (memory), and how often a target was in
            # view when drawn (the shortcut audit)
            np.save(storage_path / f"seen{suffix}_values.npy", seen)
            np.save(storage_path / f"visible{suffix}_values.npy", visible)
            seen_summary = seen_latency_summary(latency, seen, visible, name)
            summary.update(seen_summary)
            print(f"[Metrics] seen / unseen latency{name}={seen_summary[f'Latency Seen{name}']:.2f} / "
                  f"{seen_summary[f'Latency Unseen{name}']:.2f} "
                  f"visible at draw{name}={seen_summary[f'Visible at Draw Share{name}']:.2f}")
        for k in range(min(5, latency.shape[1])):
            reached = np.isfinite(latency[:, k])
            summary[f"Latency Goal {k + 1}{name}"] = float(np.median(latency[reached, k])) if reached.any() else float("nan")
        print(f"[Metrics] goals/episode{name}={goals.mean():.2f} latency ratio{name}={summary[f'Latency Ratio{name}']:.3f}")
    return summary

def _resample_polyline(points: np.ndarray, n_points: int) -> np.ndarray:
    """Resample a polyline to exactly `n_points`, evenly spaced by arc length (endpoints kept)."""
    points = np.asarray(points, dtype=np.float64)
    n_points = max(int(n_points), 2)

    seg_len = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = cum[-1]

    if total == 0.0:
        return np.repeat(points[:1], n_points, axis=0)

    s = np.linspace(0.0, total, n_points)
    return np.column_stack([np.interp(s, cum, points[:, 0]),
                            np.interp(s, cum, points[:, 1])])

def dynamic_time_warping(test_trajectory, reference_trajectory):
    """

    - The reference (a sparse waypoint polyline) is resampled to exactly as many
      points as the test trajectory, so both sequences are compared at the same
      sampling density instead of matching many dense test points against one
      far-off sparse waypoint.

    Returns -1 for an empty / degenerate input.
    """
    if len(test_trajectory) < 2 or len(reference_trajectory) < 2:
        return -1

    A = np.asarray(test_trajectory, dtype=np.float64)
    N = len(A)
    B = _resample_polyline(reference_trajectory, N)
    M = len(B)
    C = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)  # (N, M) local costs

    # D[n + 1, m + 1] = C[n, m] + min(D[n, m + 1], D[n + 1, m], D[n, m]), padded with inf so row and column 0
    # need no special case. Cells on one anti-diagonal (n + m = k) only depend on the two before, so each
    # diagonal is one vectorised step: N + M numpy calls instead of N * M Python ones (a 4096-step episode
    # took ~15 s), with the same additions in the same order
    D = np.full((N + 1, M + 1), np.inf)
    D[0, 0] = 0.0
    for k in range(N + M - 1):
        n = np.arange(max(0, k - M + 1), min(N, k + 1))
        m = k - n
        D[n + 1, m + 1] = C[n, m] + np.minimum(np.minimum(D[n, m + 1], D[n + 1, m]), D[n, m])

    return D[N, M]

def normalized_path_length(test_trajectory, reference_trajectory):

    return -1 if len(test_trajectory) == 0 else path_length(test_trajectory) / path_length(reference_trajectory)

def normalized_dynamic_time_warping(test_trajectory, reference_trajectory, success_radius, dtw=None):
    """
    nDTW (Ilharco et al. 2019): exp(-DTW / (|R| * d_th)) in [0, 1], higher is better, with
    d_th the success radius. The reference is resampled to the test trajectory's length
    inside dynamic_time_warping, so |R| = len(test_trajectory). dtw: the pair's DTW, if already computed.
    """
    dtw = dynamic_time_warping(test_trajectory, reference_trajectory) if dtw is None else dtw
    if dtw < 0:
        return -1
    return float(np.exp(-dtw / (len(test_trajectory) * success_radius)))

# Same place / left it distances of the revisit metrics: LoopLabeler's eta1 / eta2 defaults (world units, the agent
# walks at most max_speed = 13 per step). Fixed here instead of read from the aux config, so every arm is scored with
# the same definition whether or not it trained a loop closure head
REVISIT_RADIUS = 20.0
REVISIT_LEAVE = 40.0

def revisit_steps(trajectory, radius=REVISIT_RADIUS, leave=REVISIT_LEAVE, block=512):
    """
    Which steps of a trajectory come back to a place visited before, with the loop closure label's definition
    (Mirowski et al. 2017, envs/env_utils.py LoopLabeler): step t revisits if an earlier position lies within
    `radius` of p_t and the agent was farther than `leave` from p_t somewhere after it. Standing still or turning on
    the spot never counts, only leaving and coming back. (T, 2) -> (T,) bool, in blocks of rows so a 4096-step
    episode never needs the full T x T distance matrix.
    """
    points = np.asarray(trajectory, dtype=np.float32)
    steps = np.arange(len(points))
    revisit = np.zeros(len(points), dtype=bool)
    for start in range(0, len(points), block):
        rows = steps[start:start + block]
        earlier = steps[None, :] < rows[:, None]                                         # (B, T)
        dist = np.linalg.norm(points[rows, None, :] - points[None, :, :], axis=-1)        # (B, T)
        close = (dist < radius) & earlier
        far = (dist > leave) & earlier
        # Far after the first close position = left the place it stands at and came back, as in LoopLabeler
        close_seen = np.maximum.accumulate(close, axis=1)
        revisit[rows] = (close_seen & far).any(axis=1)
    return revisit

def revisited_path_fraction(trajectory, radius=REVISIT_RADIUS, leave=REVISIT_LEAVE):
    """
    Share of the walked distance spent on ground already walked, in [0, 1], lower = less doubling back:

        sum_t |p_t - p_{t-1}| * revisit_t / sum_t |p_t - p_{t-1}|

    Weighted by distance, so time spent standing in a revisited spot adds nothing. With NPL it splits the path:
    NPL * fraction is the revisited part in shortest-path lengths, NPL * (1 - fraction) the new ground. Backing out
    of a dead end counts as revisiting, so 0 is only reachable when the way to the goal needs no backtracking.
    NaN for a trajectory that never moved (a collapsed policy), which has no path to split.
    """
    points = np.asarray(trajectory, dtype=np.float64)
    if len(points) < 2:
        return float("nan")
    step = np.linalg.norm(np.diff(points, axis=0), axis=1)                               # (T-1,)
    total = step.sum()
    if total <= 0:
        return float("nan")
    return float(step[revisit_steps(points, radius, leave)[1:]].sum() / total)

def mean_revisits(fractions, success=None):
    """
    Mean over the episodes that moved (only the goal-reaching ones if `success`, the batches' masks, is given),
    NaN if none did (dropped before saving, see evaluate_model_on_metrics).
    """
    fractions = np.concatenate(fractions)
    if success is not None:
        fractions = fractions[np.concatenate(success)]
    fractions = fractions[np.isfinite(fractions)]
    return float(fractions.mean()) if len(fractions) > 0 else float("nan")

def evaluate_model_on_metrics(agent, env, episodes,
                               nr_runs, json_path, storage_path, backbone_type):
    """
    Score one trained seed and save its raw per-run values to storage_path as
    {cr,spl,dtw,ndtw,npl,rev,rev_all}_values.npy. plot_mean_of_means later aggregates the seed folders.
    All of them come from the same nr_runs completion rate runs of `episodes` episodes each, one value per run
    (score_episodes): DTW, nDTW, NPL and rev from the run's goal-reaching episodes, rev_all from all of them, since a
    policy that loops until it times out never shows up in rev.
    Until Nov 22 DTW, nDTW and NPL scored the trajectories extract_trajectory_* returns: the first nr_runs of
    num_envs parallel episodes to reach the goal, so the quickest and straightest ones (biased low).

    Every trajectory is compared with the shortest path between its own start and goal, so this
    also works with random starts/goals (with a fixed start and goal it is the room JSON's path).
    """

    # Logs the room and its start_pos -> goal_pos reference to W&B, as before
    generate_reference_trajectory(json_path)
    values = run_metrics(agent, env, episodes, nr_runs, json_path, backbone_type)

    storage_path = Path(storage_path)
    storage_path.mkdir(parents=True, exist_ok=True)
    for name, _, _ in MEAN_OF_MEANS_METRICS:
        np.save(storage_path / f"{name}_values.npy", values[name])

def run_metrics(agent, env, episodes, nr_runs, json_path, backbone_type):
    """{metric: per-run values} of evaluate_model_on_metrics, NaN runs dropped (CR and SPL never are)."""
    # A policy that never reaches the goal in a few horizons of num_envs episodes (extract_trajectory_*'s cutoff)
    # is not rolled out further
    if backbone_type == "mlp":
        _, _, nr_traj_found = extract_trajectory_mlp(agent, env, nr_runs)
        cr = completion_rate_mlp
    else:
        _, _, nr_traj_found = extract_trajectory_recurrent(agent, env, nr_runs)
        cr = completion_rate_recurrent

    if nr_traj_found == 0: # Untrained/bad policy, no successful trajectories found
        # CR and SPL are genuinely 0. DTW, nDTW and NPL are undefined without a trajectory, and 0 would read as a
        # perfect DTW, so they are saved empty and plot_mean_of_means leaves this seed out of them. No CR rollouts
        # are run here either, so the revisits of the failed episodes are not measured
        values = {name: np.array([]) for name, _, _ in MEAN_OF_MEANS_METRICS}
        values["cr"], values["spl"] = np.zeros(nr_runs), np.zeros(nr_runs)
        return values

    runs = [cr(agent, env, episodes, json_path) for _ in tqdm(range(nr_runs), desc="Evaluating completion rate")]
    values = {name: np.array([run[name] for run in runs]) for name, _, _ in MEAN_OF_MEANS_METRICS}
    # A run with no goal-reaching episode (or, for rev_all, none that moved) has nothing to score (NaN), and NaN
    # would poison every mean downstream
    return {name: v if name in ("cr", "spl") else v[np.isfinite(v)] for name, v in values.items()}

# Written by evaluate_path_metrics: the metrics whose definition changed after seeds were scored
PATH_METRICS = ("dtw", "ndtw", "npl", "rev", "rev_all")

def evaluate_path_metrics(agent, env, episodes, nr_runs, json_path, storage_path, backbone_type):
    """
    evaluate_model_on_metrics for seeds scored before the revisit metrics existed and before DTW/nDTW/NPL moved to
    the CR episodes (scripts/revisit_eval.py): the same rollouts, saving only {dtw,ndtw,npl,rev,rev_all}_values.npy
    and leaving the seed's CR and SPL as they were (unbiased already). Returns {metric: values} of those five.
    """
    values = run_metrics(agent, env, episodes, nr_runs, json_path, backbone_type)
    storage_path = Path(storage_path)
    storage_path.mkdir(parents=True, exist_ok=True)
    for name in PATH_METRICS:
        np.save(storage_path / f"{name}_values.npy", values[name])
    return {name: values[name] for name in PATH_METRICS}

# (file prefix, plot title, y-limits). CR is a percentage, see completion_rate_mlp
MEAN_OF_MEANS_METRICS = [
    ("cr",   "Completion rate (CR) [%]",               (0.0, 100.0)),
    ("spl",  "Success weighted by path length (SPL)",  (0.0, 1.0)),
    ("dtw",  "Dynamic time warping (DTW)",             None),
    ("ndtw", "Normalized DTW (nDTW)",                  (0.0, 1.0)),
    ("npl",  "Normalized path length (NPL)",           None),
    # Lower = less doubling back, see revisited_path_fraction. On the CR episodes that reached the goal, then on all of them
    ("rev",     "Revisited path fraction (successes)",    (0.0, 1.0)),
    ("rev_all", "Revisited path fraction (all episodes)", (0.0, 1.0)),
]
# Seeds saved before SPL/nDTW existed only have these, the others load as empty arrays
REQUIRED_METRICS = ("cr", "dtw", "npl")

def load_seed_metrics(metric_dir):
    """
    Return {seed: {"cr": values, "spl": values, ...}} for every seed_<s> folder in metric_dir
    holding the REQUIRED_METRICS arrays. Seeds whose job died before saving are skipped;
    optional metrics a seed lacks load as empty arrays.
    """
    per_seed = {}
    seed_dirs = sorted(Path(metric_dir).glob("seed_*"), key=lambda p: int(p.name.split("_")[-1]))
    for seed_dir in seed_dirs:
        paths = {key: seed_dir / f"{key}_values.npy" for key, _, _ in MEAN_OF_MEANS_METRICS}
        if not all(paths[key].is_file() for key in REQUIRED_METRICS):
            warnings.warn(f"Incomplete metrics in {seed_dir}, skipping it")
            continue
        per_seed[int(seed_dir.name.split("_")[-1])] = {
            key: np.load(path) if path.is_file() else np.array([]) for key, path in paths.items()}
    return per_seed

# W&B key of each metric file prefix, logged under "Metrics/" on the run of its seed
WANDB_METRIC_NAMES = {"cr": "Completion Rate", "spl": "SPL", "dtw": "DTW", "ndtw": "nDTW", "npl": "NPL",
                      "rev": "Revisited Path Fraction", "rev_all": "Revisited Path Fraction All Episodes"}

def seed_metric_summary(seed_dir):
    """
    One seed folder's final results as W&B keys: the budget-padded AUC, the best and last eval
    success rate of the learning curve, and the mean of every metric array.
    Metrics without values (DTW/nDTW/NPL when no trajectory reached the goal) are left out
    rather than logged as 0, which would read as a perfect DTW.
    """
    seed_dir = Path(seed_dir)
    summary = {}
    if (seed_dir / "auc.npy").is_file():
        summary["Metrics/AUC"] = float(np.load(seed_dir / "auc.npy")[0])
    if (seed_dir / "success_curve.npy").is_file():
        curve = np.load(seed_dir / "success_curve.npy")
        if len(curve) > 0:
            summary["Metrics/Best Eval Success Rate"] = float(curve.max())
            summary["Metrics/Final Eval Success Rate"] = float(curve[-1])
    for key, _, _ in MEAN_OF_MEANS_METRICS:
        path = seed_dir / f"{key}_values.npy"
        values = np.load(path) if path.is_file() else np.array([])
        if len(values) > 0:
            summary[f"Metrics/{WANDB_METRIC_NAMES[key]}"] = float(values.mean())
    return summary

def _gaussian_column(ax, x, mu, width, color, max_halfwidth=0.4):
    """Draw a vertical Gaussian N(mu, width^2) centred at x-position `x`."""
    if not np.isfinite(width) or width <= 0:
        # Zero spread (e.g. every run had CR = 100) or a single run -> draw a flat bar instead
        ax.hlines(mu, x - max_halfwidth, x + max_halfwidth, color=color, lw=2)
        return
    y = np.linspace(mu - 4 * width, mu + 4 * width, 200)
    pdf = norm.pdf(y, mu, width)
    w = max_halfwidth * pdf / pdf.max()  # normalise so curves never overlap
    ax.fill_betweenx(y, x - w, x + w, color=color, alpha=0.35, lw=0)
    ax.plot(x - w, y, color=color, lw=0.8)
    ax.plot(x + w, y, color=color, lw=0.8)

def plot_mean_of_means(metric_dir, title="", spread="sem", show_runs=True):
    """
    Plot each metric as one vertical Gaussian per seed, plus the mean of the per-seed means
    with its 95% CI across seeds (t-distribution, since there are few seeds).

    metric_dir: folder with one seed_<s>/ subfolder per seed, as written by evaluate_model_on_metrics
    spread: "sem" -> Gaussian width = uncertainty of each seed's mean (sd / sqrt(n))
            "sd"  -> Gaussian width = spread of individual runs
    Returns (figure, summary), summary holding the mean of means and CI half-width per metric,
    or (None, None) if metric_dir has no complete seed.
    """
    per_seed = load_seed_metrics(metric_dir)
    if not per_seed:
        return None, None

    seeds = list(per_seed)
    n_seeds = len(seeds)
    seed_colors = dict(zip(seeds, plt.cm.tab10(np.arange(n_seeds) % 10)))  # same colour per seed in every panel
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, len(MEAN_OF_MEANS_METRICS), figsize=(5 * len(MEAN_OF_MEANS_METRICS), 4.8))
    summary = {"seeds": seeds}

    for ax, (key, name, bounds) in zip(axes, MEAN_OF_MEANS_METRICS):
        # Seeds can hold different numbers of runs (DTW/NPL only score the trajectories found),
        # and none at all for DTW/NPL when the policy never reached the goal
        metric_seeds = [seed for seed in seeds if len(per_seed[seed][key]) > 0]
        runs = [per_seed[seed][key] for seed in metric_seeds]
        means = np.array([vals.mean() for vals in runs])
        n_metric_seeds = len(metric_seeds)

        if n_metric_seeds == 0:
            # No goal-reaching trajectory, or every seed was scored before this metric existed
            ax.text(0.5, 0.5, "no values", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_title(name)
            summary[key] = {"mean_of_means": float("nan"), "ci95_halfwidth": float("nan"),
                            "per_seed_means": means}
            continue

        for j, vals in enumerate(runs):
            sd = vals.std(ddof=1) if len(vals) > 1 else np.nan
            width = sd / np.sqrt(len(vals)) if spread == "sem" else sd
            _gaussian_column(ax, j, means[j], width, seed_colors[metric_seeds[j]])
            if show_runs:
                ax.scatter(j + rng.uniform(-0.08, 0.08, size=len(vals)), vals, s=8,
                           color=seed_colors[metric_seeds[j]], alpha=0.6, zorder=3)
            ax.plot(j, means[j], "ko", ms=5, zorder=4)

        # Mean of means; CI from the spread ACROSS seeds
        grand = means.mean()
        if n_metric_seeds > 1:
            sem = means.std(ddof=1) / np.sqrt(n_metric_seeds)
            half = t.ppf(0.975, n_metric_seeds - 1) * sem
            ax.axhspan(grand - half, grand + half, color="crimson", alpha=0.1,
                       label="95% CI across seeds")
        else:
            half = np.nan
        ax.axhline(grand, color="crimson", lw=1.5,
                   label=f"mean of means = {grand:.3f}")

        if bounds is not None:
            pad = 0.05 * (bounds[1] - bounds[0])
            ax.set_ylim(bounds[0] - pad, bounds[1] + pad)

        ax.set_title(name)
        ax.set_xticks(range(n_metric_seeds), [f"seed {s}" for s in metric_seeds])
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="best")

        summary[key] = {"mean_of_means": float(grand), "ci95_halfwidth": float(half),
                        "per_seed_means": means}

    fig.suptitle(f"{title}\nPer-seed Gaussians (width = {spread.upper()}, {n_seeds} seeds)")
    fig.tight_layout()
    return fig, summary
