from typing import Optional, Tuple
import wandb
import torch
import torch.nn as nn
import numpy as np
from omegaconf import DictConfig
from abc import ABC, abstractmethod
from dataclasses import dataclass
from .buffers.rollout_buffer import RolloutBatch, RolloutBuffer, RecurrentRolloutBuffer, RecurrentRolloutBatch
import torch.optim as optim
import gymnasium as gym
from tqdm import tqdm
import torch.nn.functional as F

from models.agents import PPOAgent, RecurrentPPOAgent
from models.heads import CategoricalPolicyHead, BetaPolicyHead
from .early_stopping import ConvergenceMonitor

# np.trapezoid only exists from numpy 2.0 on, environment.yaml pins numpy<2.0 (np.trapz)
trapezoid = getattr(np, "trapezoid", None) or np.trapz

@dataclass
class PPOUpdateStats:
    mean_kl: float
    mean_surrogate_loss: float
    mean_value_loss: float
    mean_entropy: float
    mean_train_rew: float
    mean_aux_loss: float = 0
    mean_depth_loss: float = 0
    mean_loop_closure_loss: float = 0
    # Gradient diagnostics (RecurrentPPO): pre-clip norm over every parameter, and the task / loop closure
    # gradient norms on the encoder and backbone, measured on the first minibatch of the update
    mean_grad_norm: float = 0
    grad_clip_fraction: float = 0
    grad_norms: dict = None
    loop_positive_rate: float = 0
    clip_fraction: float = 0
    mean_bound_loss: float = 0   # head.action_bound: bound_loss, else 0
    explained_variance: float = 0
    max_kl: float = 0
    kl_break: bool = False
    num_updates: int = 0
    

class PPO(ABC):

    # -- System --
    buffer = None
    device = "cpu"
    env = None
    eval_env = None

    # -- Architecture --
    agent = None

    # -- Algorithm Configuration --
    cfg = None


    @abstractmethod
    def collect_rollout(self):
        pass

    @abstractmethod
    def sample_mini_batch(self) -> RolloutBatch:
        pass

    @abstractmethod
    def train(self):
        pass

class MLPPPO(PPO):
    
    def __init__(self,
                buffer: RolloutBuffer | RecurrentRolloutBuffer, device: torch.device,
                env: gym.Env, eval_env: gym.Env, agent: PPOAgent | RecurrentPPOAgent,
                cfg: DictConfig
                ):
        super().__init__()

        # -- System --
        self.buffer = buffer
        self.device = device
        self.env = env
        self.eval_env = eval_env
        
        # -- Architecture --
        self.agent = agent

        # -- Algorithm Configuration --
        self.learning_rate = cfg.algorithm.lr
        self.base_lr = cfg.algorithm.lr
        self.anneal_lr = bool(cfg.algorithm.get("anneal_lr", False))

        # -- Training Iterations --
        self.n_iterations = cfg.algorithm.n_iterations
        self.mini_batch = cfg.algorithm.mini_batch_size
        self.n_epochs = cfg.algorithm.n_epochs
        self.save_interval = cfg.algorithm.save_interval
        self.eval_interval = max(1, int(cfg.algorithm.get("eval_interval", 1)))

        # -- Early Stopping --
        self.early_stopper = ConvergenceMonitor(cfg.algorithm.early_stopping)

        # With several goals per episode (env.on_goal, E8) every eval episode runs to the time limit, so the eval
        # score is goals per episode, not a rate: early stopping's 0.95 threshold would stop at the first goal
        self.multi_goal = cfg.env.get("on_goal", "end") != "end"
        if self.multi_goal and cfg.algorithm.early_stopping.enabled:
            raise ValueError("env.on_goal respawn / new_goal needs algorithm.early_stopping.enabled=false")
        self.eval_score_name = "Eval Goals per Episode" if self.multi_goal else "Eval Success Rate"

        # -- Auxiliary Flag --
        self.aux_flag = cfg.head.auxiliary_head.enabled
        self.depth_coeff = cfg.head.auxiliary_head.depth_coeff

        # -- Seed (x-axis of the final AUC, so runs in a group plot as AUC vs. seed) --
        self.seed = cfg.seed

        # -- Constants
        self.gamma = cfg.env.gamma
        self.gae_lambda = cfg.algorithm.gae_lambda
        self.clip_esilon = cfg.algorithm.clip_epsilon
        self.entropy_coeff = cfg.algorithm.entropy_coeff
        self.val_coeff = cfg.algorithm.val_coeff
        self.task_coeff = cfg.algorithm.task_coeff
        self.target_kl = cfg.algorithm.target_kl
        self.max_grad_norm = cfg.algorithm.max_grad_norm


        self.optimizer = optim.Adam(params=self.agent.parameters(), lr=self.learning_rate)

        # Discrete and Beta policies have no Gaussian (mu, std), their KL is estimated from the log-prob ratio
        self.discrete = isinstance(self.agent.actor, (CategoricalPolicyHead, BetaPolicyHead))

        # head.action_bound: bound_loss penalises the clipped Gaussian's mean beyond the action bounds
        self.bound_loss_coeff = (cfg.head.get("bound_loss_coeff", 0.01)
                                 if cfg.head.get("action_bound", "clip") == "bound_loss"
                                 and cfg.env.get("action_type", "continuous") == "continuous" else 0.0)

        # Learning curve and AUC of the last train() call, saved by train.py next to the metrics
        self.eval_success_curve = []
        if wandb.run is not None:
            # Runs stop at different steps, so the curves share their own axis (see log_eval_auc for the padding)
            wandb.run.define_metric("Iteration")
            wandb.run.define_metric("Curves/*", step_metric="Iteration")
        self.auc = None


    def collect_rollout(self, obs: dict, done: torch.Tensor):

        with torch.no_grad():

            for _ in range(self.buffer.num_steps):

                # reset() re-casts every env's rays even when its mask is empty, so skip the no-op call
                if done.any():
                    new_obs, _ = self.env.reset(done=done)
                    obs["rays"][done]    = new_obs["rays"][done]
                    obs["proprio"][done] = new_obs["proprio"][done]

                action, clipped_action, action_log_prob, action_mu, action_std, value = self.agent.select_action(obs)
                next_obs, reward, terminated, truncated, info = self.env.step(clipped_action)
                done = terminated | truncated

                # Bootstrap time-limit cutoffs only: reaching the goal on the last step is a true terminal
                bootstrap_val = self.agent.get_value(next_obs)
                reward += self.gamma * bootstrap_val * (truncated & ~terminated).float()

                self.buffer.store(
                    obs=obs,
                    act=action,
                    logp=action_log_prob,
                    mu=action_mu,
                    std=action_std,
                    val=value,
                    done=terminated | truncated,
                    rew=reward,
                )

                obs = next_obs

            last_val = self.agent.get_value(obs)
            self.buffer.compute_returns(last_val)

        return obs, done

    def sample_mini_batch(self, batch: RolloutBatch):
        total_samples = self.buffer.num_steps * self.buffer.num_envs

        # rays: (T, E, C, R) → (T*E, C, R); proprio: (T, E, 4) → (T*E, 4)
        # (with frame stacking, an extra stack-size dim rides along after E and is kept intact)
        flat_rays    = batch.rays.reshape(total_samples, *batch.rays.shape[2:])
        flat_proprio = batch.proprio.reshape(total_samples, *batch.proprio.shape[2:])
        flat_act     = batch.act.reshape(total_samples, -1)
        flat_logp    = batch.logp.reshape(total_samples)
        flat_mu      = batch.mu.reshape(total_samples, -1)
        flat_std     = batch.std.reshape(total_samples, -1)
        flat_val     = batch.val.reshape(total_samples)
        flat_ret     = batch.ret.reshape(total_samples)
        flat_adv     = batch.adv.reshape(total_samples)
        flat_done    = batch.done.reshape(total_samples)

        for _ in range(self.n_epochs):
            indices = torch.randperm(total_samples, requires_grad=False, device=self.device)

            for start in range(0, total_samples, self.mini_batch):
                end = start + self.mini_batch
                idx = indices[start:end]
                yield RolloutBatch(
                    rays=flat_rays[idx],
                    proprio=flat_proprio[idx],
                    act=flat_act[idx],
                    logp=flat_logp[idx],
                    mu=flat_mu[idx],
                    std=flat_std[idx],
                    val=flat_val[idx],
                    ret=flat_ret[idx],
                    adv=flat_adv[idx],
                    done=flat_done[idx],
                )

    def evaluate_actions(self, obs: dict, actions: torch.Tensor):

        # Function only relevant to PPO so keep it here instead of in the Agent classes

        h = self.agent(obs)
        self.agent.actor.update_distribution(h)
        logp = self.agent.actor.log_prob_action(actions)
        mu = self.agent.actor.action_mean
        std = self.agent.actor.action_std
        entropy = self.agent.actor.entropy
        val = self.agent.critic(h).squeeze(-1)

        return logp, mu, std, entropy, val

    def compute_surrogate_loss(self, logp_batch, old_logp_batch, adv_batch):
        ratio = torch.exp(logp_batch - old_logp_batch)
        cliped_ratio = torch.clamp(ratio, 1 - self.clip_esilon, 1 + self.clip_esilon)
        surrogate_loss = -torch.min(ratio * adv_batch, cliped_ratio * adv_batch).mean()
        return surrogate_loss

    def compute_value_loss(self, val_batch, old_val_batch, ret_batch):
        value_loss_unclipped = (val_batch - ret_batch) ** 2
        value_clipped = old_val_batch + torch.clamp(val_batch - old_val_batch, -self.clip_esilon, self.clip_esilon)
        value_loss_clipped = (value_clipped - ret_batch) ** 2
        return torch.max(value_loss_unclipped, value_loss_clipped).mean()

    def compute_entropy_loss(self, entropy_batch):
        # entropy_batch is already the per-sample entropy summed over action dims
        # (shape (B,)). Average over the batch — do NOT sum, or the term scales
        # with mini_batch_size and dwarfs the surrogate/value losses (which pins
        # log_std at its clamp ceiling).
        return -entropy_batch.mean()

    def compute_aux_loss(self, obs_batch: torch.Tensor):
        if not self.aux_flag:
            return torch.tensor(0.0, device=self.device)
        else:
            # Depth loss: predict the normalized ray distances from the observation embedding
            obs_embed_feat = self.agent.embed_obs(obs_batch)                   # (W*B, D)
            dist_pred = self.agent.depth_forward(obs_embed_feat)               # (W*B, R)
            
            rays = obs_batch["rays"]
            if rays.dim() == 4:
                rays = rays[:, -1]  # Frame-stacked (B, F, C, R): the current frame is the last one in the stack
            dist_labels = rays[..., 3, :].reshape(-1, rays.shape[-1])          # channel 3: normalized distance

            depth_loss = F.mse_loss(dist_pred, dist_labels)
            return depth_loss

    def compute_bound_loss(self, mu_batch):
        """
        Mean over samples of sum_d (relu(mu_d - high_d)^2 + relu(low_d - mu_d)^2), rl_games' bounds loss: 0 inside the
        action bounds, and outside them the one gradient on the mean that doesn't vanish when every sample clamps
        to the same action (head.action_bound: bound_loss).
        """
        excess = F.relu(mu_batch - self.agent.action_high).pow(2) + F.relu(self.agent.action_low - mu_batch).pow(2)
        return excess.sum(dim=-1).mean()

    def compute_kl(self, old_mu_batch, old_std_batch, mu_batch, std_batch, logp_batch, old_logp_batch):
        if self.discrete:
            # k3 estimator of KL(old||new) (Schulman, "Approximating KL Divergence"): unbiased, always >= 0
            log_ratio = logp_batch - old_logp_batch
            return ((torch.exp(log_ratio) - 1) - log_ratio).mean()
        return self.compute_kl_mean(old_mu_batch, old_std_batch, mu_batch, std_batch)

    def compute_kl_mean(self, old_mu_batch, old_std_batch, mu_batch, std_batch):

        kl_per_dim = (
            torch.log(std_batch / old_std_batch) + (old_std_batch.pow(2) + (old_mu_batch - mu_batch).pow(2))
            / (2 * std_batch.pow(2)) - 0.5 )

        kl_per_sample = torch.sum(kl_per_dim, dim=-1)

        return kl_per_sample.mean()

    def adjust_learning_rate(self, kl, current_lr, min_lr=1e-5, max_lr=1e-3):
            new_lr = current_lr
            if kl > self.target_kl * 2.0:
                new_lr = max(current_lr / 1.5, min_lr)
            elif kl < self.target_kl / 1.5 and kl > 0:
                new_lr = min(current_lr * 1.5, max_lr)
            return new_lr

    def anneal_learning_rate(self, iteration: int):
        """Linearly decay the LR from base_lr to 0 over n_iterations."""
        frac = max(0.0, 1.0 - (iteration - 1) / self.n_iterations)
        self.learning_rate = frac * self.base_lr
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.learning_rate

    def update(self):

        rollout_batch = self.buffer.get()

        mean_kl = 0
        max_kl = 0.0
        kl_break = False
        mean_entropy = 0
        mean_surrogate_loss = 0
        mean_val_loss = 0
        mean_aux_loss = 0
        mean_depth_loss = 0
        mean_loop_closure_loss = 0
        mean_train_rew = 0
        mean_clip_fraction = 0
        mean_bound_loss = 0
        num_updates = 0

        flat_ret = rollout_batch.ret.reshape(-1)
        flat_val = rollout_batch.val.reshape(-1)
        var_returns = flat_ret.var()
        explained_variance = (1 - (flat_ret - flat_val).var() / (var_returns + 1e-8)).item()

        for mini_batch in self.sample_mini_batch(rollout_batch):

            obs_batch      = {"rays": mini_batch.rays, "proprio": mini_batch.proprio}
            act_batch      = mini_batch.act
            old_logp_batch = mini_batch.logp
            old_mu_batch   = mini_batch.mu
            old_std_batch  = mini_batch.std
            old_val_batch  = mini_batch.val
            ret_batch      = mini_batch.ret
            adv_batch      = mini_batch.adv

            # Normalize adv_batch
            adv_batch = (adv_batch - adv_batch.mean()) / (adv_batch.std() + 1e-8)

            logp_batch, mu_batch, std_batch, entropy_batch, val_batch = self.evaluate_actions(obs_batch, act_batch)

            ratio = torch.exp(logp_batch - old_logp_batch)
            kl = self.compute_kl(old_mu_batch, old_std_batch, mu_batch, std_batch, logp_batch, old_logp_batch)
            kl_val = kl.item()
            max_kl = max(max_kl, kl_val)

            # Hard trust-region guard: bail out of the remaining epochs/minibatches
            # for this rollout once the *running mean* KL over this update exceeds
            # 1.5 * target_kl, so a drifting policy can't be destroyed by the tail
            # end of the epoch loop. Running mean (not per-minibatch KL) is used so
            # the threshold is on the same scale as the logged "Mean KL-Divergence".
            if self.target_kl is not None:
                running_mean_kl = (mean_kl + kl_val) / (num_updates + 1)
                if running_mean_kl > 1.5 * self.target_kl:
                    kl_break = True
                    break

            # KL-reactive LR control is mutually exclusive with LR annealing.
            if self.target_kl is not None and not self.anneal_lr:
                self.learning_rate = self.adjust_learning_rate(kl, self.learning_rate)
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = self.learning_rate

            surrogate_loss = self.compute_surrogate_loss(logp_batch, old_logp_batch, adv_batch)
            value_loss = self.compute_value_loss(val_batch, old_val_batch, ret_batch)
            entropy_loss = self.compute_entropy_loss(entropy_batch)
            depth_loss = self.compute_aux_loss(obs_batch)
            aux_loss = self.depth_coeff * depth_loss
            task_loss = surrogate_loss + self.val_coeff * value_loss + self.entropy_coeff * entropy_loss
            if self.bound_loss_coeff:
                bound_loss = self.compute_bound_loss(mu_batch)
                task_loss = task_loss + self.bound_loss_coeff * bound_loss
                mean_bound_loss += bound_loss.item()
            loss = self.task_coeff * task_loss + aux_loss

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.agent.parameters(), max_norm=self.max_grad_norm)
            self.optimizer.step()

            mean_kl += kl.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_val_loss += value_loss.item()
            mean_entropy += entropy_batch.mean().item()
            mean_aux_loss += aux_loss.item()
            mean_depth_loss += depth_loss.item()
            mean_train_rew += ret_batch.mean().item()
            mean_clip_fraction += ((ratio - 1).abs() > self.clip_esilon).float().mean().item()
            num_updates += 1

        completed_updates = num_updates
        num_updates = max(num_updates, 1)
        mean_kl /= num_updates
        mean_surrogate_loss /= num_updates
        mean_val_loss /= num_updates
        mean_entropy /= num_updates
        mean_aux_loss /= num_updates
        mean_depth_loss /= num_updates
        mean_train_rew /= num_updates
        mean_clip_fraction /= num_updates
        mean_bound_loss /= num_updates

        return PPOUpdateStats(
            mean_kl=mean_kl,
            mean_surrogate_loss=mean_surrogate_loss,
            mean_value_loss=mean_val_loss,
            mean_entropy=mean_entropy,
            mean_aux_loss=mean_aux_loss,
            mean_depth_loss=mean_depth_loss,
            mean_train_rew=mean_train_rew,
            clip_fraction=mean_clip_fraction,
            mean_bound_loss=mean_bound_loss,
            explained_variance=explained_variance,
            max_kl=max_kl,
            kl_break=kl_break,
            num_updates=completed_updates,
        )

    def evaluate_policy(self):
        if self.eval_env is None:
            return None, None, None

        # One vectorized pass: eval_env.num_envs episodes run in parallel. Each env
        # is scored only up to its first termination/truncation (mask `active`);
        # envs keep stepping afterwards but their contribution is frozen.
        num_envs = self.eval_env.num_envs
        returns = torch.zeros(num_envs, device=self.device)
        lengths = torch.zeros(num_envs, device=self.device)
        goals   = torch.zeros(num_envs, device=self.device)
        active  = torch.ones(num_envs, dtype=torch.bool, device=self.device)

        self.agent.eval()
        with torch.no_grad():
            obs, _ = self.eval_env.reset()

            while active.any():
                action = self.agent.predict_action(obs)
                obs, reward, terminated, truncated, info = self.eval_env.step(action)

                returns += reward * active
                lengths += active
                # terminated also covers failures (wrong goal region). A success ends the episode (at most one
                # goal, so the mean is the success rate) unless env.on_goal starts a new trial (goals per episode)
                goals   += (info["success"] & active).float()
                active &= ~(terminated | truncated)

        self.agent.train()
        return returns.mean().item(), lengths.float().mean().item(), goals.mean().item()

    def budget_eval_steps(self):
        """Number of evaluations a run that never stops early does: every eval_interval plus the last iteration."""
        return self.n_iterations // self.eval_interval + int(self.n_iterations % self.eval_interval != 0)

    def eval_curve_data(self, iteration, eval_success_rate):
        """W&B keys of one point of the Curves/* panels."""
        return {
            "Iteration": iteration,
            f"Curves/{self.eval_score_name}": eval_success_rate,
            f"Curves/Best {self.eval_score_name} EMA": self.early_stopper.best,
        }

    def log_eval_auc(self, eval_steps, mean_eval_success_rates):
        """
        Logs the normalized area under the mean_eval_success_rate curve (x-axis in env eval steps),
        i.e. the average evaluation success rate over the full training budget.

        A run that stops early is padded with its last success rate up to the evaluations it would have
        done without early stopping. Otherwise every run is scored over its own horizon, and a fast learner
        that stops early could tie with (or lose to) a slow one that crawls up to the threshold.

        With several goals per episode (env.on_goal) the curve is goals per episode, so the AUC is the mean goals
        per episode over the budget, not in [0, 1], and compares only runs with the same episode length.
        """
        if len(mean_eval_success_rates) == 0:
            return

        budget = max(self.budget_eval_steps(), eval_steps)
        curve = list(mean_eval_success_rates) + [mean_eval_success_rates[-1]] * (budget - eval_steps)

        # Unit spacing between evaluations: n points span n - 1, so this is the mean height in [0, 1]
        auc = (trapezoid(curve) / (budget - 1) if budget > 1
               else curve[0])
        self.eval_success_curve = np.asarray(mean_eval_success_rates, dtype=np.float32)
        self.auc = float(auc)

        if wandb.run is None:
            return
        wandb.run.define_metric("auc/*", step_metric="auc/seed")
        wandb.log({
            "auc/seed": self.seed,
            "auc/eval_return_auc": auc,
            "auc/iterations": eval_steps,
        })

        # Hold the last values up to the budget, the same padding as the AUC: every run then spans the same
        # x-axis and W&B can average a group. The raw "Eval Success Rate" panel keeps the real stopping points
        for evaluation in range(eval_steps, budget):
            wandb.log(self.eval_curve_data(min((evaluation + 1) * self.eval_interval, self.n_iterations),
                                           mean_eval_success_rates[-1]))

        # One value per run: in the summary (runs table), logged it would be a single dot at the run's last step
        wandb.run.summary[f"Best {self.eval_score_name} EMA"] = self.early_stopper.best
        if eval_steps < budget:
            wandb.run.summary["Early stopping"] = eval_steps * self.eval_interval

    def train(self, run_dir = None):

        self.agent.train()
        obs, _ = self.env.reset()
        done = torch.zeros(self.buffer.num_envs, dtype=torch.bool, device=self.device)

        steps_per_iter = self.buffer.num_steps * self.buffer.num_envs
        mean_eval_success_rates = [] # Learning curve for the Area under the Curve
        eval_steps = 0

        for iter in tqdm(range(self.n_iterations), desc="Training"):

            iteration = iter + 1
            if self.anneal_lr:
                self.anneal_learning_rate(iteration)

            obs, done = self.collect_rollout(obs, done)
            stats = self.update()

            eval_due = iteration % self.eval_interval == 0 or iteration == self.n_iterations
            if eval_due:
                mean_eval_return, mean_eval_length, mean_eval_success_rate = self.evaluate_policy()
                if mean_eval_success_rate is not None:
                    eval_steps+=1
                    mean_eval_success_rates.append(mean_eval_success_rate)
                converged = self.early_stopper.step(mean_eval_success_rate)
            else:
                mean_eval_return, mean_eval_length, mean_eval_success_rate = None, None, None
                converged = False

            eval_return_str = f"{mean_eval_return:.4f}" if mean_eval_return is not None else "n/a"
            eval_length_str = f"{mean_eval_length:.2f}" if mean_eval_length is not None else "n/a"
            eval_success_str = f"{mean_eval_success_rate:.2f}" if mean_eval_success_rate is not None else "n/a"
            print(
            f"[PPO] iteration={iteration}/{self.n_iterations} "
            f"step={self.buffer.num_steps * iteration * self.buffer.num_envs} "
            f"global_std={self.agent.actor.action_std.mean().item():.4f} "
            f"mean_kl={stats.mean_kl:.4f} "
            f"max_kl={stats.max_kl:.4f} "
            f"kl_break={int(stats.kl_break)} "
            f"mean_surrogate_loss={stats.mean_surrogate_loss:.4f} "
            f"mean_value_loss={stats.mean_value_loss:.4f} "
            f"mean_entropy={stats.mean_entropy:.4f} "
            f"mean_train_rew={stats.mean_train_rew:.4f} "
            f"eval_return={eval_return_str} "
            f"eval_length={eval_length_str} "
            f"eval_success_rate={eval_success_str} "
            )

            if wandb.run is not None:
                log_data = {
                    f"Global Std": self.agent.actor.action_std.mean().item(),
                    f"Mean KL-Divergence": stats.mean_kl,
                    f"Max KL-Divergence": stats.max_kl,
                    f"KL Break": int(stats.kl_break),
                    f"Updates": stats.num_updates,
                    f"Mean Surrogate Loss": stats.mean_surrogate_loss,
                    f"Mean Value Loss": stats.mean_value_loss,
                    f"Mean Entropy": stats.mean_entropy,
                    f"Mean Train Return": stats.mean_train_rew,
                    f"Learning Rate": self.learning_rate,
                    f"Clip Fraction": stats.clip_fraction,
                    f"Bound Loss": stats.mean_bound_loss,
                    f"Explained Variance": stats.explained_variance,
                }
                if self.aux_flag:
                    # Aux loss is the weighted sum; depth / loop closure are logged unweighted
                    log_data[f"Mean Aux Loss"] = stats.mean_aux_loss
                    log_data[f"Mean Depth Loss"] = stats.mean_depth_loss
                    if isinstance(self, RecurrentPPO):
                        log_data[f"Mean Loop Closure Loss"] = stats.mean_loop_closure_loss
                if mean_eval_return is not None:
                    log_data[f"Mean Eval Return"] = mean_eval_return
                    log_data[f"Mean Eval Length"] = mean_eval_length
                    log_data[self.eval_score_name] = mean_eval_success_rate
                    log_data.update(self.eval_curve_data(iteration, mean_eval_success_rate))
                wandb.log(log_data)

            if run_dir is not None:
                if eval_due and self.early_stopper.improved:
                    self.agent.save_model(run_dir / "best.pt", self.optimizer)

                if iteration % self.save_interval == 0 or iteration == self.n_iterations:
                    model_path = run_dir / f"iter_{iteration}.pt"
                    self.agent.save_model(model_path, self.optimizer)

            if converged:
                msg = (
                    f"[PPO] Early stopping at iteration={iteration}/{self.n_iterations}: "
                    f"eval success rate plateaued (best EMA={self.early_stopper.best:.4f})"
                )
                print(msg)
                break

        self.log_eval_auc(eval_steps, mean_eval_success_rates)

class RecurrentPPO(MLPPPO):
    def __init__(self, num_layers: int, hidden_size: int, minibatch_size: int, bptt_window: int,  cfg: DictConfig,
                  **kwargs):
        super().__init__(cfg=cfg, **kwargs)

        self.loop_labeler = None
        self.loop_closure_grad = "full"
        self.zero_speed_fraction = 0.0
        if cfg.head.auxiliary_head.enabled:
            from envs import LoopLabeler  # deferred: envs -> utils.geometry -> utils -> algorithms is circular at module scope
            self.depth_coeff = cfg.head.auxiliary_head.depth_coeff
            self.loop_closure_coeff = cfg.head.auxiliary_head.loop_closure_coeff
            # unwrapped: agent_pos / max_steps live on the base NavigationEnv, not on the FrameStackWrapper
            self.loop_labeler = LoopLabeler(
                num_envs=self.buffer.num_envs,
                max_len=self.env.unwrapped.max_steps,
                eta1=cfg.head.auxiliary_head.eta1,
                eta2=cfg.head.auxiliary_head.eta2,
                env=self.env.unwrapped, device=self.device
            )
            # Envs that respawned after a goal on the last step (env.on_goal=respawn), see collect_rollout
            self.loop_respawned = torch.zeros(self.buffer.num_envs, dtype=torch.bool, device=self.device)
            self.loop_closure_grad = cfg.head.auxiliary_head.get("loop_closure_grad", "full")
            if self.loop_closure_grad not in ("full", "backbone", "probe"):
                raise ValueError(f"head.auxiliary_head.loop_closure_grad must be full, backbone or probe, "
                                 f"got {self.loop_closure_grad}")
            # backbone: the loop closure loss only accumulates into these, see update()
            self.loop_closure_params = (list(self.agent.backbone_model.parameters())
                                        + list(self.agent.loop_closure_head.parameters()))

        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.bptt_window_size = bptt_window
        if self.buffer.num_envs % minibatch_size != 0:
            raise ValueError(
                f"For RecurrentPPO, it must hold that num_envs % minibatch_size == 0 "
                f"Current num_envs: {self.buffer.num_envs}, minibatch_size: {minibatch_size}"
            )
        self.mini_batch = minibatch_size

    def compute_aux_loss(self, obs_batch: dict, hidden_features: torch.Tensor,
                          loop_labels: torch.Tensor):
        # obs_batch rays: (W, B, C, R) or frame-stacked (W, B, F, C, R)
        # hidden_features: (W*B, H), time-major. loop_labels: (W, B)
        # Returns the depth and loop closure losses, unweighted.

        # Depth loss: predict the normalized ray distances from the observation embedding
        obs_embed_feat = self.agent.embed_obs(obs_batch)                   # (W*B, D)
        dist_pred = self.agent.depth_forward(obs_embed_feat)               # (W*B, R)

        rays = obs_batch["rays"]
        if rays.dim() == 5:
            rays = rays[:, :, -1]  # Frame-stacked: the current frame is the last one in the stack
        dist_labels = rays[..., 3, :].reshape(-1, rays.shape[-1])          # channel 3: normalized distance

        depth_loss = F.mse_loss(dist_pred, dist_labels)

        # Loop closure loss: predict from the LSTM hidden state whether the current position was already visited
        # probe: detached, so the loss trains the head only and leaves the LSTM and encoder as the RL loss made them
        if self.loop_closure_grad == "probe":
            hidden_features = hidden_features.detach()
        loop_pred = self.agent.loop_closure_forward(hidden_features)       # (W*B, 1) logits
        loop_closure_loss = F.binary_cross_entropy_with_logits(loop_pred.squeeze(-1), loop_labels.reshape(-1))

        return depth_loss, loop_closure_loss

    def compute_grad_norms(self, task_loss: torch.Tensor, loop_closure_loss: torch.Tensor = None):
        """
        L2 norms of the weighted task and loop closure gradients on the encoder and the backbone, as update()
        applies them (backbone / probe routing included), e.g. to check whether the aux loss swamps the shared
        features. Two to four extra backward passes, so it runs on one minibatch per update.
        """
        modules = {"Encoder": self.agent.obs_embed_model, "Backbone": self.agent.backbone_model}
        losses = {"Task": self.task_coeff * task_loss}
        if loop_closure_loss is not None:
            losses["Loop Closure"] = self.loop_closure_coeff * loop_closure_loss

        norms = {}
        for loss_name, loss in losses.items():
            for module_name, module in modules.items():
                # backbone routing never lets the loop closure gradient reach the encoder (probe: the detach does it)
                blocked = loss_name == "Loop Closure" and module_name == "Encoder" and self.loop_closure_grad == "backbone"
                params = [p for p in module.parameters() if p.requires_grad]
                grads = [] if blocked else torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
                sq_norm = sum((g.pow(2).sum() for g in grads if g is not None), torch.tensor(0.0, device=self.device))
                norms[f"{loss_name} Grad Norm {module_name}"] = sq_norm.sqrt().item()
        return norms

    def collect_rollout(self, obs: torch.Tensor, lstm_state: Tuple[torch.Tensor, torch.Tensor],
                         done: torch.Tensor, episode_starts: torch.Tensor):

        # Share of env steps whose speed command is 0 after clamping (continuous: the Gaussian mean sits below 0),
        # the signature of an agent that stopped moving
        zero_speed_steps = 0
        with torch.no_grad():
            for _ in range(self.buffer.num_steps):

                # reset() re-casts every env's rays even when its mask is empty, so skip the no-op call
                if done.any():
                    new_obs, _ = self.env.reset(done=done)
                    obs["rays"][done]    = new_obs["rays"][done]
                    obs["proprio"][done] = new_obs["proprio"][done]

                # Auxiliary Loss: Reset trajectories here, then label the current position p_t
                # (before env.step) so the label matches obs_t and the hidden state computed from it
                # A respawn after a goal (env.on_goal=respawn, E8) teleports the agent, so it starts a new trajectory
                # too: otherwise the jump would count a return to the old trial's places as a loop. The flag of the
                # last step carries over to the next rollout. new_goal keeps the agent where it is, so its path goes on
                loop_labels = None
                if self.loop_labeler is not None:
                    self.loop_labeler.reset_traj(episode_starts | self.loop_respawned)
                    loop_labels = self.loop_labeler.step() # Check if reached an already seen position before

                # Store incoming state to rollout buffer
                in_lstm_state = lstm_state

                (action, action_clipped,
                    action_log_prob, action_mu, action_std,
                    value, lstm_state) = self.agent.select_action(obs, lstm_state, episode_starts)
                zero_speed_steps += (action_clipped[:, 1] <= 0).sum().item()   # action = (turning, speed)
                next_obs, reward, terminated, truncated, info = self.env.step(action_clipped)
                done = terminated | truncated
                if self.loop_labeler is not None and self.env.unwrapped.on_goal == "respawn":
                    self.loop_respawned = info["goal_event"] & ~done                       # (E,)

                # Bootstrap time-limit cutoffs only: reaching the goal on the last step is a true terminal
                bootstrap_val = self.agent.get_value(next_obs, lstm_state, torch.zeros_like(done))
                reward += self.gamma * bootstrap_val * (truncated & ~terminated).float()

                # fill buffer
                self.buffer.store(
                    obs=obs,
                    act=action,
                    logp=action_log_prob,
                    mu=action_mu,
                    std=action_std,
                    val=value,
                    done=done,
                    rew=reward,
                    ep_starts=episode_starts,
                    hidden_states=in_lstm_state[0],
                    cell_states=in_lstm_state[1],
                    loop_labels=loop_labels
                )

                obs = next_obs
                episode_starts = done

            last_val = self.agent.get_value(obs, lstm_state, torch.zeros_like(done))
            self.buffer.compute_returns(last_val)

        self.zero_speed_fraction = zero_speed_steps / (self.buffer.num_steps * self.buffer.num_envs)
        return obs, lstm_state, done, episode_starts

    def sample_mini_batch(self, mini_batch: RecurrentRolloutBatch):
        # Shuffle env index only, to keep time axis ordered for proper recurrent state evolution
        # For every random env index batch, go over steps on window size steps to compute gradients over window size
        # i.e.: Truncated BPTT.
      
        rollout_batch = mini_batch.rollout
        num_steps = self.buffer.num_steps

        for _ in range(self.n_epochs):
            env_ids = torch.randperm(self.buffer.num_envs, device=self.device)

            for start in range(0, self.buffer.num_envs, self.mini_batch):
                end = start + self.mini_batch
                batch_env_ids = env_ids[start:end]

                for w_start in range(0, num_steps, self.bptt_window_size):
                    w_end = min(w_start + self.bptt_window_size, num_steps)

                    yield (RecurrentRolloutBatch(
                        rollout= RolloutBatch(rays=rollout_batch.rays[w_start:w_end, batch_env_ids],
                                            proprio=rollout_batch.proprio[w_start:w_end, batch_env_ids],
                                            act=rollout_batch.act[w_start:w_end, batch_env_ids],
                                            logp=rollout_batch.logp[w_start:w_end, batch_env_ids],
                                            mu=rollout_batch.mu[w_start:w_end, batch_env_ids],
                                            std=rollout_batch.std[w_start:w_end, batch_env_ids],
                                            val=rollout_batch.val[w_start:w_end, batch_env_ids],
                                            ret=rollout_batch.ret[w_start:w_end, batch_env_ids],
                                            adv=rollout_batch.adv[w_start:w_end, batch_env_ids],
                                            done=rollout_batch.done[w_start:w_end, batch_env_ids],
                                            ),
                            ep_start = mini_batch.ep_start[w_start:w_end, batch_env_ids],
                            hidden_state = mini_batch.hidden_state[w_start, :, batch_env_ids],
                            cell_state = mini_batch.cell_state[w_start, :, batch_env_ids],
                            loop_labels = mini_batch.loop_labels[w_start:w_end, batch_env_ids]
                            )
                        , batch_env_ids)

    def update(self):

        recurrent_rollout_batch = self.buffer.get()
        rollout_batch = recurrent_rollout_batch.rollout

        mean_kl = 0
        max_kl = 0.0
        kl_break = False
        mean_entropy = 0
        mean_surrogate_loss = 0
        mean_val_loss = 0
        mean_aux_loss = 0
        mean_depth_loss = 0
        mean_loop_closure_loss = 0
        mean_train_rew = 0
        mean_clip_fraction = 0
        mean_bound_loss = 0
        mean_grad_norm = 0
        grad_clip_fraction = 0
        grad_norms = {}
        num_updates = 0

        flat_ret = rollout_batch.ret.reshape(-1)
        flat_val = rollout_batch.val.reshape(-1)
        # algorithm.value_norm: the critic is fit to normalised returns, with stats that include this rollout
        value_norm = getattr(self.agent, "value_norm", None)
        if value_norm is not None:
            value_norm.update(flat_ret)
        var_returns = flat_ret.var()
        explained_variance = (1 - (flat_ret - flat_val).var() / (var_returns + 1e-8)).item()
        # Share of steps labelled as loop closures: an agent that stops moving drives it to 0
        loop_positive_rate = recurrent_rollout_batch.loop_labels.mean().item()

        for bptt_window_batch, bptt_window_env_ids in self.sample_mini_batch(recurrent_rollout_batch):

            mini_batch = bptt_window_batch.rollout

            obs_batch = {"rays": mini_batch.rays, "proprio": mini_batch.proprio}
            episode_start_batch = bptt_window_batch.ep_start

            act_batch = mini_batch.act.reshape(-1, *mini_batch.act.shape[2:])
            old_logp_batch = mini_batch.logp.reshape(-1)
            old_mu_batch = mini_batch.mu.reshape(-1, *mini_batch.mu.shape[2:])
            old_std_batch = mini_batch.std.reshape(-1, *mini_batch.std.shape[2:])
            old_val_batch = mini_batch.val.reshape(-1)
            ret_batch = mini_batch.ret.reshape(-1)
            adv_batch = mini_batch.adv.reshape(-1)

            hidden_state_batch = bptt_window_batch.hidden_state
            cell_state_batch = bptt_window_batch.cell_state

            # Normalize advantage
            adv_batch = (adv_batch - adv_batch.mean()) / (adv_batch.std() + 1e-8) 

            logp_batch, mu_batch, std_batch, entropy_batch, val_batch, hidden = self.agent.evaluate_actions(
                obs_batch,
                (hidden_state_batch, cell_state_batch),
                episode_start_batch, act_batch
            )

            ratio = torch.exp(logp_batch - old_logp_batch)
            if num_updates == 0 and abs(ratio.mean().item() - 1.0) > 0.05:
                print(f"[RecurrentPPO] first-minibatch ratio={ratio.mean().item():.4f} (expected ~1.0), BPTT replay is inconsistent with collection")

            kl = self.compute_kl(old_mu_batch, old_std_batch, mu_batch, std_batch, logp_batch, old_logp_batch)
            kl_val = kl.item()
            max_kl = max(max_kl, kl_val)

            # Hard trust-region guard (see MLPPPO.update): stop the epoch loop once
            # the running-mean KL over this update exceeds 1.5 * target_kl.
            if self.target_kl is not None:
                running_mean_kl = (mean_kl + kl_val) / (num_updates + 1)
                if running_mean_kl > 1.5 * self.target_kl:
                    kl_break = True
                    break

            surrogate_loss = self.compute_surrogate_loss(logp_batch, old_logp_batch, adv_batch)
            if value_norm is not None:
                # val_batch is the raw (normalised) critic output; the stored values and returns are in return units
                value_loss = self.compute_value_loss(val_batch, value_norm.normalize(old_val_batch),
                                                     value_norm.normalize(ret_batch))
            else:
                value_loss = self.compute_value_loss(val_batch, old_val_batch, ret_batch)
            entropy_loss = self.compute_entropy_loss(entropy_batch)
            task_loss = surrogate_loss + self.val_coeff * value_loss + self.entropy_coeff * entropy_loss
            if self.bound_loss_coeff:
                bound_loss = self.compute_bound_loss(mu_batch)
                task_loss = task_loss + self.bound_loss_coeff * bound_loss
                mean_bound_loss += bound_loss.item()

            aux_loss = torch.tensor(0.0, device=self.device)
            depth_loss = torch.tensor(0.0, device=self.device)
            loop_closure_loss = torch.tensor(0.0, device=self.device)
            if self.loop_labeler is not None:
                depth_loss, loop_closure_loss = self.compute_aux_loss(obs_batch, hidden,
                                                                      bptt_window_batch.loop_labels)
                aux_loss = self.depth_coeff * depth_loss + self.loop_closure_coeff * loop_closure_loss

            loss = self.task_coeff * task_loss + aux_loss

            if num_updates == 0:
                grad_norms = self.compute_grad_norms(task_loss, loop_closure_loss if self.loop_labeler is not None else None)

            self.optimizer.zero_grad()
            if self.loop_labeler is not None and self.loop_closure_grad == "backbone":
                # Every loss but loop closure trains every module it reaches. Loop closure only accumulates into
                # the LSTM and its head: the same LSTM gradient as one summed backward, but none on the encoder.
                # A second LSTM pass on detached encoder features would give the same, at one more forward.
                (self.task_coeff * task_loss + self.depth_coeff * depth_loss).backward(retain_graph=True)
                (self.loop_closure_coeff * loop_closure_loss).backward(inputs=self.loop_closure_params)
            else:
                loss.backward()
            # Pre-clip norm over every parameter: clipping scales the actor / critic gradients too, so an aux
            # gradient that pushes it past max_grad_norm also shrinks the policy update
            grad_norm = nn.utils.clip_grad_norm_(self.agent.parameters(), max_norm=self.max_grad_norm).item()
            self.optimizer.step()

            mean_kl += kl.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_val_loss += value_loss.item()
            mean_entropy += entropy_batch.mean().item()
            mean_aux_loss += aux_loss.item()
            mean_depth_loss += depth_loss.item()
            mean_loop_closure_loss += loop_closure_loss.item()
            mean_grad_norm += grad_norm
            grad_clip_fraction += float(grad_norm > self.max_grad_norm)
            mean_train_rew += ret_batch.mean().item()
            mean_clip_fraction += ((ratio - 1).abs() > self.clip_esilon).float().mean().item()
            num_updates += 1

        completed_updates = num_updates
        num_updates = max(num_updates, 1)
        mean_kl /= num_updates
        mean_surrogate_loss /= num_updates
        mean_val_loss /= num_updates
        mean_entropy /= num_updates
        mean_aux_loss /= num_updates
        mean_depth_loss /= num_updates
        mean_loop_closure_loss /= num_updates
        mean_train_rew /= num_updates
        mean_clip_fraction /= num_updates
        mean_bound_loss /= num_updates
        mean_grad_norm /= num_updates
        grad_clip_fraction /= num_updates

        return PPOUpdateStats(
            mean_kl=mean_kl,
            mean_surrogate_loss=mean_surrogate_loss,
            mean_value_loss=mean_val_loss,
            mean_entropy=mean_entropy,
            mean_aux_loss=mean_aux_loss,
            mean_depth_loss=mean_depth_loss,
            mean_loop_closure_loss=mean_loop_closure_loss,
            mean_grad_norm=mean_grad_norm,
            grad_clip_fraction=grad_clip_fraction,
            grad_norms=grad_norms,
            loop_positive_rate=loop_positive_rate,
            mean_train_rew=mean_train_rew,
            clip_fraction=mean_clip_fraction,
            mean_bound_loss=mean_bound_loss,
            explained_variance=explained_variance,
            max_kl=max_kl,
            kl_break=kl_break,
            num_updates=completed_updates)
    
    def evaluate_policy(self):
        if self.eval_env is None:
            return None, None, None

        # One vectorized pass: eval_env.num_envs episodes run in parallel, each
        # scored only up to its first termination/truncation (mask `active`).
        num_envs = self.eval_env.num_envs
        returns = torch.zeros(num_envs, device=self.device)
        lengths = torch.zeros(num_envs, device=self.device)
        goals   = torch.zeros(num_envs, device=self.device)
        active  = torch.ones(num_envs, dtype=torch.bool, device=self.device)

        lstm_state = (
            torch.zeros((self.num_layers, num_envs, self.hidden_size), dtype=torch.float, device=self.device),
            torch.zeros((self.num_layers, num_envs, self.hidden_size), dtype=torch.float, device=self.device)
        )

        self.agent.eval()
        with torch.no_grad():
            obs, _ = self.eval_env.reset()
            done = torch.zeros(num_envs, dtype=torch.bool, device=self.device)

            while active.any():
                action, lstm_state = self.agent.predict_action(obs, lstm_state, done)
                obs, reward, terminated, truncated, info = self.eval_env.step(action)
                done = terminated | truncated

                returns += reward * active
                lengths += active
                # Success rate, or goals per episode with env.on_goal respawn / new_goal (see MLPPPO.evaluate_policy)
                goals   += (info["success"] & active).float()
                active &= ~done

        self.agent.train()
        return returns.mean().item(), lengths.float().mean().item(), goals.mean().item()

    def train(self, run_dir = None):

        self.agent.train()
        obs, _ = self.env.reset()
        done = torch.zeros(self.buffer.num_envs, dtype=torch.bool, device=self.device)
        episode_starts = torch.ones(self.buffer.num_envs, dtype=torch.bool, device=self.device)

        steps_per_iter = self.buffer.num_steps * self.buffer.num_envs
        eval_success_rates = [] # Learning curve for the Area under the Curve
        eval_steps = 0

        rollout_lstm_state = (
            torch.zeros((self.num_layers, self.buffer.num_envs, self.hidden_size),
                        dtype=torch.float, device=self.device),
            torch.zeros((self.num_layers, self.buffer.num_envs, self.hidden_size),
                         dtype=torch.float, device=self.device)
        )


        iterations_bar = tqdm(iterable=range(self.n_iterations), total=self.n_iterations,
                              desc="Training PPO")

        for iter in iterations_bar:

            iteration = iter + 1
            if self.anneal_lr:
                self.anneal_learning_rate(iteration)

            obs, rollout_lstm_state, done, episode_starts = self.collect_rollout(obs, rollout_lstm_state, done, episode_starts)
            stats = self.update()

            eval_due = iteration % self.eval_interval == 0 or iteration == self.n_iterations
            if eval_due:
                mean_eval_return, mean_eval_length, eval_success_rate = self.evaluate_policy()
                if eval_success_rate is not None:
                    eval_steps += 1
                    eval_success_rates.append(eval_success_rate)
                # Early stopping runs on the success rate over the eval rollouts, which unlike the
                # return does not depend on max_steps (the reward is scaled by 1/max_steps)
                converged = self.early_stopper.step(eval_success_rate)
            else:
                mean_eval_return, mean_eval_length, eval_success_rate = None, None, None
                converged = False

            eval_return_str = f"{mean_eval_return:.4f}" if mean_eval_return is not None else "n/a"
            eval_length_str = f"{mean_eval_length:.2f}" if mean_eval_length is not None else "n/a"
            eval_success_str = f"{eval_success_rate:.2f}" if eval_success_rate is not None else "n/a"
            print(
            f"[PPO] iteration={iteration}/{self.n_iterations} "
            f"step={self.buffer.num_steps * iteration * self.buffer.num_envs} "
            f"global_std={self.agent.actor.action_std.mean().item():.4f} "
            f"mean_kl={stats.mean_kl:.4f} "
            f"max_kl={stats.max_kl:.4f} "
            f"kl_break={int(stats.kl_break)} "
            f"mean_surrogate_loss={stats.mean_surrogate_loss:.4f} "
            f"mean_value_loss={stats.mean_value_loss:.4f} "
            f"mean_entropy={stats.mean_entropy:.4f} "
            f"mean_train_rew={stats.mean_train_rew:.4f} "
            f"eval_return={eval_return_str} "
            f"eval_length={eval_length_str} "
            f"eval_success_rate={eval_success_str} "
            )

            if wandb.run is not None:
                log_data = {
                    f"Global Std": self.agent.actor.action_std.mean().item(),
                    f"Mean KL-Divergence": stats.mean_kl,
                    f"Max KL-Divergence": stats.max_kl,
                    f"KL Break": int(stats.kl_break),
                    f"Updates": stats.num_updates,
                    f"Mean Surrogate Loss": stats.mean_surrogate_loss,
                    f"Mean Value Loss": stats.mean_value_loss,
                    f"Mean Entropy": stats.mean_entropy,
                    f"Mean Train Return": stats.mean_train_rew,
                    f"Learning Rate": self.learning_rate,
                    f"Clip Fraction": stats.clip_fraction,
                    f"Bound Loss": stats.mean_bound_loss,
                    f"Explained Variance": stats.explained_variance,
                    f"Mean Grad Norm": stats.mean_grad_norm,
                    f"Grad Clip Fraction": stats.grad_clip_fraction,
                    f"Zero Speed Fraction": self.zero_speed_fraction,
                }
                # Task / Loop Closure Grad Norm {Encoder, Backbone}, weighted as in the loss
                log_data.update(stats.grad_norms or {})
                if self.aux_flag:
                    # Aux loss is the weighted sum; depth / loop closure are logged unweighted
                    log_data[f"Mean Aux Loss"] = stats.mean_aux_loss
                    log_data[f"Mean Depth Loss"] = stats.mean_depth_loss
                    if isinstance(self, RecurrentPPO):
                        log_data[f"Mean Loop Closure Loss"] = stats.mean_loop_closure_loss
                        log_data[f"Loop Closure Positive Rate"] = stats.loop_positive_rate
                if mean_eval_return is not None:
                    log_data[f"Mean Eval Return"] = mean_eval_return
                    log_data[f"Mean Eval Length"] = mean_eval_length
                    log_data[self.eval_score_name] = eval_success_rate
                    log_data.update(self.eval_curve_data(iteration, eval_success_rate))
                wandb.log(log_data)

            if run_dir is not None:
                if eval_due and self.early_stopper.improved:
                    self.agent.save_model(run_dir / "best.pt", self.optimizer)

                if iteration % self.save_interval == 0 or iteration == self.n_iterations:
                    model_path = run_dir / f"iter_{iteration}.pt"
                    self.agent.save_model(model_path, self.optimizer)

            if converged:
                msg = (
                    f"[PPO] Early stopping at iteration={iteration}/{self.n_iterations}: "
                    f"eval success rate plateaued (best EMA={self.early_stopper.best:.4f})"
                )
                print(msg)
                break

        self.log_eval_auc(eval_steps, eval_success_rates)
