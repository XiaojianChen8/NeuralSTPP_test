# Copyright (c) Facebook, Inc. and its affiliates.

import math
import torch
import torch.nn as nn

import flow_layers
from .cnf import TimeVariableCNF, build_fc_odefunc, max_rms_norm


class AuxODEFunc(nn.Module):

    def __init__(self, func, dim, aux_dim, aux_odefunc, time_offset):
        super().__init__()
        self.func = func
        self.dim = dim
        self.aux_dim = aux_dim
        self.aux_odefunc = aux_odefunc
        self.time_offset = time_offset

    def forward(self, t, state):
        x, h = state[:, :self.dim], state[:, self.dim:]
        a = h[:, -self.aux_dim:]  # Only use a subset of h if aux_dim < h dim
        dx = self.func(t, torch.cat([x, a], dim=1))
        dh = self.aux_odefunc(t - self.time_offset, h)
        return torch.cat([dx, dh], dim=1)


class JumpCNF(nn.Module):

    time_offset = 2.0

    def __init__(
        self,
        dim=2,                      # 输入空间的维度（如 2 表示二维空间）
        hidden_dims=[64, 64, 64],   # CNF 中 ODE 函数的隐藏层维度列表（MLP 结构），表示构造一个三层隐藏层的 MLP（每层 64 单元）
        aux_dim=0,                  # 辅助状态维度 h(t) 的大小（由 temporal 模型提供）
        aux_odefunc=None,           # 辅助状态的微分函数 dh/dt（用于联合建模）
        layer_type="concat",        # CNF 中隐藏层类型：如 "concat" 或其他结构类型
        actfn="softplus",           # 激活函数类型：如 "relu"、"tanh"、"softplus"
        zero_init=True,             # 是否对最后一层使用零初始化（常用于稳定训练）
        tol=1e-4,                   # ODE 解算精度容差，用于 torchdiffeq 的积分器
        otreg_strength=0.0          # 可选的最优传输正则化强度（用于能量/雅可比范数）
    ):
        super().__init__()

        self.aux_dim = aux_dim
        func = build_fc_odefunc(dim + self.aux_dim, hidden_dims, out_dim=dim, nonzero_dim=dim, layer_type=layer_type, actfn=actfn, zero_init=zero_init)

        if self.aux_dim > 0:
            assert aux_odefunc is not None
            odefunc = AuxODEFunc(func, dim, aux_dim, aux_odefunc, self.time_offset)
        else:
            odefunc = func

        assert isinstance(odefunc, nn.Module)

        self.cnf = TimeVariableCNF(odefunc, dim, tol=tol, method="dopri5", energy_regularization=otreg_strength, jacnorm_regularization=otreg_strength)

        self.inst_flow = flow_layers.HypernetworkRadialFlow(dim, cond_dim=1 + dim + aux_dim, nflows=4)

        self.z_mean = nn.Parameter(torch.zeros(1, dim))
        self.z_logstd = nn.Parameter(torch.zeros(1, dim))

    def logprob(self, event_times, spatial_locations, input_mask=None, aux_state=None):
        return self._cond_logliks(event_times, spatial_locations, input_mask, aux_state)

    def _cond_logliks(self, event_times, spatial_locations, input_mask=None, aux_state=None):
        """
        Args:
            event_times: (N, T)
            spatial_locations: (N, T, D)
            input_mask: (N, T) or None
            aux_state: (N, T, D_a)

        Returns:
            A tensor of shape (N, T) containing the conditional log probabilities.
        """

        if input_mask is None:
            input_mask = torch.ones_like(event_times)

        assert event_times.shape == input_mask.shape
        assert event_times.shape[:2] == spatial_locations.shape[:2]
        if aux_state is not None:
            assert event_times.shape[:2] == aux_state.shape[:2]

        N, T, D = spatial_locations.shape
        self.cnf.nfe = 0

        input_mask = input_mask.bool()

        if aux_state is not None:
            aux_state = aux_state

        # =========================================================================
        # 步骤 1: 时间轴平移 (Time Shifting)
        # =========================================================================
        # 操作：将物理时间 t 整体向右平移一个偏移量 (默认为 2.0)。
        # 意义：强制 ODE 求解器在远离零点 (t >= 2.0) 的正区间内工作，
        #      防止神经网络在 t=0 附近出现梯度消失或数值震荡。
        # 注意：后续在 AuxODEFunc 内部调用时间模型时，会执行 `t - time_offset` 还原回物理时间。
        event_times = self.time_offset + event_times
        # =========================================================================
        # 步骤 2: 构造“预热”起点 (Prepend Zero for Warm-up)
        # =========================================================================
        # 操作：在平移后的时间序列前，拼接一个 0.0。
        #       拼接后的序列变为：[0.0, 2.0+t1, 2.0+t2, ..., 2.0+tn]
        #
        # 核心机制解析：
        # 1. 制造“虚空”行程 (The Gap [0.0, 2.0]):
        #    ODE 求解器将从 t=0.0 (ODE时间) 积分到 t=2.0 (物理起始点)。
        #    在此期间没有观测数据，完全依靠 ODE 动力学方程演化。
        #
        # 2. 隐状态软启动 (Hidden State Soft Initialization):
        #    - 在 t=0.0 时，隐状态 h 初始化为全 0 向量 (Zero Initialization)。
        #    - 在 t=0.0 -> 2.0 期间，h 从全 0 逐渐演化为一个“非零且符合动力学规律”的状态。
        #    - 当到达 t=2.0 (即物理时刻 0) 时，模型获得了一个自适应的初始状态 h_0，
        #      而非僵硬地强制使用全 0 向量开始处理真实数据。
        event_times = torch.cat([torch.zeros(N, 1).to(event_times), event_times], dim=1)  # (N, 1 + T)

        # 对应补充了冷启动部分
        input_mask = torch.cat([torch.ones(N, 1).to(input_mask), input_mask], dim=1)

        for i in range(T):

            # Mask out the integration if either t0 or t1 has input_mask == 0.
            t0 = event_times[:, -i - 1].mul(input_mask[:, -i - 1]).mul(input_mask[:, -i - 2]).reshape(N, 1).expand(N, i + 1).reshape(-1)
            t1 = event_times[:, -i - 2].mul(input_mask[:, -i - 1]).mul(input_mask[:, -i - 2]).reshape(N, 1).expand(N, i + 1).reshape(-1)

            if i == 0:
                xs = spatial_locations[:, -1].reshape(N, 1, D)
                dlogps = torch.zeros(N, 1).to(xs)
            else:
                xs = torch.cat([
                    spatial_locations[:, -i - 1].reshape(N, 1, D),
                    xs,
                ], dim=1)
                dlogps = torch.cat([
                    torch.zeros(N, 1).to(xs),
                    dlogps,
                ], dim=1)

            xs = xs.reshape(-1, D)
            dlogps = dlogps.reshape(-1)

            norm_fn = None
            if aux_state is not None:
                D_a = aux_state.shape[-1]
                auxs = aux_state[:, -i - 1:, :].expand(N, i + 1, D_a).reshape(-1, D_a)
                inputs = [xs, auxs]
                norm_fn = max_rms_norm([a.shape for a in inputs])
                xs = torch.cat(inputs, dim=1)
            
            # 1. 连续流模块：负责事件间隔期间的平滑演化
            xs, dlogps = self.cnf.integrate(t0, t1, xs, dlogps, method="dopri5" if i < T - 1 and self.training else "dopri5", norm=norm_fn)

            xs, auxs = xs[:, :D], xs[:, D:]

            # Apply instantaneous flow
            if i < T - 1:
                obs_x = spatial_locations[:, -i - 2].reshape(N, 1, D).expand(N, i + 1, D).reshape(-1, D)
                obs_t = event_times[:, -i - 2].reshape(N, 1).expand(N, i + 1).reshape(-1, 1)
                cond = torch.cat([obs_t, obs_x, auxs[:, -self.aux_dim:]], dim=1)  # (N * (i + 1), 1 + D + D_a)
                xs, dlogps = self.inst_flow(xs, logpx=dlogps, cond=cond)

            xs = xs.reshape(N, i + 1, D)
            dlogps = dlogps.reshape(N, i + 1)
            dlogps = torch.where(input_mask[:, -i - 1:], dlogps, torch.zeros_like(dlogps))

        logpz = gaussian_loglik(xs, self.z_mean.expand_as(xs), self.z_logstd.expand_as(xs)).sum(-1)  # (N, T)
        logpx = logpz - dlogps

        return torch.where(input_mask[:, 1:], logpx, torch.zeros_like(logpx))

    def spatial_conditional_logprob_fn(self, t, event_times, spatial_locations, aux_state=None):
        """
        Args:
            t: scalar
            event_times: (T,)
            spatial_locations: (T, D)
            aux_state: (T + 1, D_a)

        Returns a function that takes locations (N, D) and returns (N,) the logprob at time t.
        """
        T, D = spatial_locations.shape

        def loglikelihood_fn(s):
            bsz = s.shape[0]
            bsz_event_times = event_times[None].expand(bsz, T)
            bsz_event_times = torch.cat([bsz_event_times, torch.ones(bsz, 1).to(bsz_event_times) * t], dim=1)
            bsz_spatial_locations = spatial_locations[None].expand(bsz, T, D)
            bsz_spatial_locations = torch.cat([bsz_spatial_locations, s.reshape(bsz, 1, D)], dim=1)

            if aux_state is not None:
                bsz_aux_state = aux_state.reshape(1, T + 1, -1).expand(bsz, -1, -1)
            else:
                bsz_aux_state = None

            return self.logprob(bsz_event_times, bsz_spatial_locations, input_mask=None, aux_state=bsz_aux_state).sum(1)

        return loglikelihood_fn

    def vector_field_fn(self, t, event_times, spatial_locations, aux_state=None):
        """
        Args:
            t: scalar
            event_times: (T,)
            spatial_locations: (T, D)
            aux_state: (T + 1, D_a)

        Returns a function that takes locations (N, D) and returns the (N, D) vector field at time t.
        """

        T, D = spatial_locations.shape

        def vecfield_fn(s):
            bsz = s.shape[0]

            xs = s.reshape(bsz, D)
            if aux_state is not None:
                D_a = aux_state.shape[-1]
                auxs = aux_state[-1, :].reshape(1, D_a).expand(bsz, D_a)
                inputs = [xs, auxs]
                xs = torch.cat(inputs, dim=1)

            dx = self.cnf.func(t, xs)[:, :D]
            return dx

        return vecfield_fn


def gaussian_loglik(z, mean, log_std):
    mean = mean + torch.tensor(0.)
    log_std = log_std + torch.tensor(0.)
    c = torch.tensor([math.log(2 * math.pi)]).to(z)
    inv_sigma = torch.exp(-log_std)
    tmp = (z - mean) * inv_sigma
    return -0.5 * (tmp * tmp + 2 * log_std + c)


def zero_init_linear(d_in, d_out):
    m = nn.Linear(d_in, d_out, bias=False)
    m.weight.data.fill_(0.)
    return m


class ConditionalSequential(nn.Module):

    def __init__(self, input_layers, cond_layers, actfn_layers):
        super().__init__()
        assert len(input_layers) == len(cond_layers) and len(input_layers) - 1 == len(actfn_layers)
        self.input_layers = nn.ModuleList(input_layers)
        self.cond_layers = nn.ModuleList(cond_layers)
        self.actfn_layers = nn.ModuleList(actfn_layers)

    def forward(self, x, cond):
        for il, cl, act in zip(self.input_layers, self.cond_layers, self.actfn_layers):
            x = il(x) + cl(cond)
            x = act(x)
        x = self.input_layers[-1](x) + self.cond_layers[-1](cond)
        return x
