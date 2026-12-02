from typing import Sequence
import math
import torch
import torch.nn as nn


LAYER_NORM_MODES = ("none", "input", "cell")


class LayerNormLSTM(nn.Module):
    """
    Multi-layer LSTM with layer normalisation (Ba, Kiros & Hinton 2016, arXiv:1607.06450):

        i, f, g, o = LN(W_x x) + LN(W_h h) + b
        c' = sigmoid(f) * c + sigmoid(i) * tanh(g)
        h' = sigmoid(o) * tanh(LN(c'))

    Same call as nn.LSTM for one step, x (1, B, D) and (h, c) each (num_layers, B, H) -> (out (1, B, H), (h', c')),
    and the same input_size / hidden_size / num_layers attributes, so SimpleLSTM's loop and the buffers are unchanged.
    Normalising the cell before its tanh keeps tanh(c) out of saturation: in E8 (Nov 26) the plain LSTM summed a
    near-constant input into its cell until 30-75% of the units sat at |c| > 2.5, and its output stopped depending
    on the observation. The weights are named weight_ih_l{k} / weight_hh_l{k} / bias_l{k} like nn.LSTM's, so
    utils.factory.init_weights treats both alike.
    """

    def __init__(self, input_size: int, hidden_size: int, num_layers: int):
        super().__init__()
        self.input_size, self.hidden_size, self.num_layers = input_size, hidden_size, num_layers
        bound = 1.0 / math.sqrt(hidden_size)   # nn.LSTM's default init
        for k in range(num_layers):
            in_dim = input_size if k == 0 else hidden_size
            self.register_parameter(f"weight_ih_l{k}", nn.Parameter(torch.empty(4 * hidden_size, in_dim).uniform_(-bound, bound)))
            self.register_parameter(f"weight_hh_l{k}", nn.Parameter(torch.empty(4 * hidden_size, hidden_size).uniform_(-bound, bound)))
            # One bias: the two LayerNorms' own shifts would make a second one redundant
            self.register_parameter(f"bias_l{k}", nn.Parameter(torch.zeros(4 * hidden_size)))
        self.ln_ih = nn.ModuleList([nn.LayerNorm(4 * hidden_size) for _ in range(num_layers)])
        self.ln_hh = nn.ModuleList([nn.LayerNorm(4 * hidden_size) for _ in range(num_layers)])
        self.ln_cell = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        h0, c0 = state                                                               # (L, B, H) each
        inp = x[0]                                                                   # (B, D)
        hs, cs = [], []
        for k in range(self.num_layers):
            gates = (self.ln_ih[k](inp @ getattr(self, f"weight_ih_l{k}").T)
                     + self.ln_hh[k](h0[k] @ getattr(self, f"weight_hh_l{k}").T)
                     + getattr(self, f"bias_l{k}"))                                  # (B, 4H)
            i, f, g, o = gates.chunk(4, dim=-1)
            c = torch.sigmoid(f) * c0[k] + torch.sigmoid(i) * torch.tanh(g)          # (B, H)
            h = torch.sigmoid(o) * torch.tanh(self.ln_cell[k](c))                    # (B, H)
            hs.append(h); cs.append(c)
            inp = h
        return inp.unsqueeze(0), (torch.stack(hs), torch.stack(cs))


class SimpleLSTM(nn.Module):
    """
    Simple LSTM backbone that receives observation embeddings and outputs features for the heads

    Args:
        input_dim: Dimension size of the input features: (B, input_dim)
        feature_dim: Dimenson of the LSTM hidden units feature size and also the feature dimension fed into heads: (B, feature_dim)
        layer_norm: none | input (LayerNorm on the embedding before the LSTM) | cell (LayerNormLSTM)
    """

    def __init__(self, input_dim: int, feature_dim: int, num_layers: int, layer_norm: str = "none"):
        super().__init__()

        if layer_norm not in LAYER_NORM_MODES:
            raise ValueError(f"backbone.layer_norm must be one of {LAYER_NORM_MODES}, got {layer_norm}")
        # Identity has no parameters, so checkpoints without layer norm load as before
        self.input_norm = nn.LayerNorm(input_dim) if layer_norm == "input" else nn.Identity()
        if layer_norm == "cell":
            self.lstm = LayerNormLSTM(input_size=input_dim, hidden_size=feature_dim, num_layers=num_layers)
        else:
            self.lstm = nn.LSTM(input_size=input_dim,
                                    hidden_size=feature_dim,
                                    num_layers=num_layers,
                                    )

    @property
    def num_layers(self):
        return self.lstm.num_layers

    @property
    def hidden_size(self):
        return self.lstm.hidden_size

    # --- INSPIRATION: Code seen on https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/,
    # on how stable-baselines3 implemented LSTM layers
    def forward(self, input_feats: torch.Tensor, lstm_state: tuple[torch.Tensor, torch.Tensor], done: torch.Tensor):

        batch_size = lstm_state[0].shape[1]
        hidden = self.input_norm(input_feats).reshape((-1, batch_size, self.lstm.input_size))
        done = done.reshape((-1, batch_size)).float()
        new_hidden = []
        for features, episode_start in zip(hidden, done):
            h, lstm_state = self.lstm(
                features.unsqueeze(0), # Shape: (1, batch_size, feature_dim)
                (
                (1.0 - episode_start).view(1,batch_size,1) * lstm_state[0],
                (1.0 - episode_start).view(1,batch_size,1) * lstm_state[1],
                ),
            )
            new_hidden += [h]

        new_hidden = torch.flatten(torch.cat(new_hidden), 0, 1)
        return new_hidden, lstm_state


class SimpleGRU(nn.Module):
    """
    GRU backbone with the same interface as SimpleLSTM, so buffers, RecurrentPPO and the
    rollout code stay unchanged: the state is still a (hidden, cell) tuple, where the cell
    entry is carried along as zeros and ignored.

    Args:
        input_dim: Dimension size of the input features: (B, input_dim)
        feature_dim: Dimension of the GRU hidden units and of the features fed into the heads: (B, feature_dim)
        layer_norm: none | input (LayerNorm on the embedding before the GRU); no layer-normalised GRU cell yet
    """

    def __init__(self, input_dim: int, feature_dim: int, num_layers: int, layer_norm: str = "none"):
        super().__init__()

        if layer_norm not in ("none", "input"):
            raise ValueError(f"backbone.layer_norm for the GRU must be none or input, got {layer_norm}")
        self.input_norm = nn.LayerNorm(input_dim) if layer_norm == "input" else nn.Identity()
        self.gru = nn.GRU(input_size=input_dim,
                          hidden_size=feature_dim,
                          num_layers=num_layers,
                          )

    @property
    def num_layers(self):
        return self.gru.num_layers

    @property
    def hidden_size(self):
        return self.gru.hidden_size

    def forward(self, input_feats: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor], done: torch.Tensor):

        batch_size = state[0].shape[1]
        hidden = self.input_norm(input_feats).reshape((-1, batch_size, self.gru.input_size))
        done = done.reshape((-1, batch_size)).float()
        h_state, unused_cell = state
        new_hidden = []
        for features, episode_start in zip(hidden, done):
            h, h_state = self.gru(
                features.unsqueeze(0), # Shape: (1, batch_size, feature_dim)
                (1.0 - episode_start).view(1, batch_size, 1) * h_state,
            )
            new_hidden += [h]

        new_hidden = torch.flatten(torch.cat(new_hidden), 0, 1)
        return new_hidden, (h_state, torch.zeros_like(unused_cell))


class NAVA3C(nn.Module):

    """
    LSTM Backbone for the NAVA3C architecture from the paper:

        Learning to Navigate in Complex Environments: https://arxiv.org/abs/1611.03673

    """
    def __init__(self,
                input_dim: int,
                feature_dim: Sequence[int],
                num_layers: Sequence[int],
                velocity_dim: int,
                last_action_dim: int
                ):
        
        super().__init__() 
        
        # input_dim + 1 since it receives observation embeddings + last reward
        self.first_lstm = SimpleLSTM(input_dim=input_dim + 1, feature_dim=feature_dim[0], num_layers=num_layers[0])

        # Takes in observation embeddings, hidden state of the first lstm, current velocity and last action
        self.second_lstm = SimpleLSTM(input_dim=input_dim + feature_dim[0] + velocity_dim + last_action_dim,
                                      feature_dim=feature_dim[1],
                                      num_layers=num_layers[1])
        
    def forward(self,
                    input_feats: torch.Tensor,
                    lstm_states: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
                    dones: torch.Tensor,
                    last_rewards: torch.Tensor,
                    velocities: torch.Tensor,
                    last_actions: torch.Tensor
            ):

            lstm_state_1, lstm_state_2 = lstm_states

            first_input = torch.cat([input_feats, last_rewards], dim=-1)

            new_hidden, lstm_state_1 = self.first_lstm(first_input, lstm_state_1, dones)

            second_input = torch.cat([input_feats, new_hidden, velocities, last_actions], dim=-1)

            new_hidden, lstm_state_2 = self.second_lstm(second_input, lstm_state_2, dones)

            return new_hidden, (lstm_state_1, lstm_state_2)
            








        



