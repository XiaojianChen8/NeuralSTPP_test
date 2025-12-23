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

        # --------------------------------------
        # 构造空间流的向量场函数 f(x, h, t)
        # - 对应论文中公式 (16) 右边的 f(t, x_t, h_t)
        # - 输入维度为 dim + aux_dim，即 x(t) 与辅助状态 h(t) 的拼接
        # --------------------------------------
        func = build_fc_odefunc(
            dim + self.aux_dim,      # 输入拼接向量 [x(t); h(t)]
            hidden_dims, 
            out_dim=dim,             # 输出维度为 dx/dt，等于 x 的维度
            nonzero_dim=dim,         # 前 dim 个维度为主输入，aux_dim 对应辅助项
            layer_type=layer_type, 
            actfn=actfn, 
            zero_init=zero_init
        )

        # --------------------------------------
        # 若启用辅助状态维度（aux_dim > 0），则同时建模 dh/dt
        # - 通过 AuxODEFunc 实现联合建模：
        #     输入为 [x; h]，输出为 [dx/dt; dh/dt]
        #     其中：
        #         dx/dt = f(t, x, h)，由 build_fc_odefunc 构造（对应论文公式 (16) 右边）
        #         dh/dt = aux_odefunc(t, h)
        # - h(t) 为时间模块生成的隐藏状态向量，维度一般为 128
        # - 空间建模中通常只取前一半维度（如 64）作为 h(t) 的空间条件项（aux_dim）
        #
        # 🔁 关于 h(t) 的两种处理方式：
        #   ✅ 若 aux_odefunc = self.temporal_model.hidden_state_dynamics：
        #       ⇒ 则 h(t) 在空间积分过程中会继续动态演化（dh/dt ≠ 0）
        #       ⇒ 这是“动态 h(t)”，实现空间与时间的联合建模
        #
        #   ✅ 若 aux_odefunc = zero_diffeq：
        #       ⇒ 则 dh/dt = 0，即 h(t) 保持不变
        #       ⇒ 这时 h(t) 视为静态条件，仅作为输入拼接到 x(t) 之后
        #       ⇒ 常用于简化模型或 ablation 分析
        #
        # 🚨 注意：
        # - 空间建模中所使用的 h(t) 始终来源于时间模块
        # - 两者共享同一个 h(t)，但空间部分仅使用其一部分且可选更新
        # --------------------------------------
        if self.aux_dim > 0:
            assert aux_odefunc is not None
            odefunc = AuxODEFunc(func, dim, aux_dim, aux_odefunc, self.time_offset)
        else:
            odefunc = func


        assert isinstance(odefunc, nn.Module)

        # -----------------------------------------
        # 🔄 CNF 模块初始化（连续流建模）：
        # -----------------------------------------
        # - 构建 CNF（Continuous Normalizing Flow）模块，用于建模事件间的连续空间演化：
        #     对应公式 (16)：dx/dt = f(t, x, h)
        # - 使用的是 TimeVariableCNF，支持每个样本不同的时间区间 [t0, t1]
        # - 初始化阶段仅注册模型结构，不执行积分运算
        # - 实际计算通过 .integrate(t0, t1, x, logpx) 调用完成，
        #   并自动将 dummy 时间 [0, 1] 映射到真实区间 [t0, t1]
        # - 正则项 energy_regularization / jacnorm_regularization 控制能量约束与雅可比范数
        self.cnf = TimeVariableCNF(
            odefunc,                     # 动力学函数 f(t, x, h)（可能包含 dh/dt）
            dim,                         # 主变量（如 x）的维度
            tol=tol,                     # ODE 解算器的精度容差
            method="dopri5",             # 使用的积分方法（经典 Runge-Kutta）
            energy_regularization=otreg_strength,   # 能量正则项（可选）
            jacnorm_regularization=otreg_strength   # 雅可比正则项（可选）
        )

        # -----------------------------------------
        # ⚡️ InstFlow 模块初始化（瞬时跳跃建模）：
        # -----------------------------------------
        # - 建模 jump 类型的变换：x_i+1 ← inst_flow(x_i+1-, t_i+1)
        # - 使用条件径向流（Radial Flow），条件变量为 [t, x, h] 的拼接
        # - cond_dim = 1 (时间) + dim (空间状态) + aux_dim (辅助状态维度)
        # - 模型支持多个流（nflows=4），增强表达能力
        self.inst_flow = flow_layers.HypernetworkRadialFlow(
            dim,                         # 输入/输出空间维度
            cond_dim=1 + dim + aux_dim, # 条件输入维度（t, x, h）
            nflows=4                     # 使用的流个数
        )

        # =========================================================
        # 🔄 两者协同的完整流程（时序）：
        # ---------------------------------------------------------
        # 连续流动：
        #     x_{i+1-} = CNF.integrate(x_i, t_i → t_{i+1})
        # 瞬时跳跃：
        #     x_{i+1}  ← inst_flow(x_{i+1-}, t_{i+1})
        # =========================================================


        self.z_mean = nn.Parameter(torch.zeros(1, dim))
        self.z_logstd = nn.Parameter(torch.zeros(1, dim))

    def logprob(self, event_times, spatial_locations, input_mask=None, aux_state=None):
        return self._cond_logliks(event_times, spatial_locations, input_mask, aux_state)

    def _cond_logliks(self, event_times, spatial_locations, input_mask=None, aux_state=None):
        """
        Args:
            event_times: (N, T) — 每个样本的事件时间序列
            spatial_locations: (N, T, D) — 每个事件对应的空间位置
            input_mask: (N, T) — 指示哪些事件是有效的（1 表示有效）
            aux_state: (N, T, D_a) — 辅助隐藏状态（如 h(t)），可选

        Returns:
            logpx: (N, T) — 每个空间事件的条件 log 概率 log p(x_i | t_i, h_i)
        """

        # -----------------------------
        # 1. 输入校验与默认值处理
        # -----------------------------
        if input_mask is None:
            input_mask = torch.ones_like(event_times)  # 若无 mask，则全部视为有效事件

        assert event_times.shape == input_mask.shape
        assert event_times.shape[:2] == spatial_locations.shape[:2]
        if aux_state is not None:
            assert event_times.shape[:2] == aux_state.shape[:2]

        N, T, D = spatial_locations.shape
        self.cnf.nfe = 0  # 重置 CNF 中的函数调用次数计数器
        input_mask = input_mask.bool()  # 显式转为布尔类型

        # -----------------------------
        # 2. 时间偏移处理（加上 offset）
        # -----------------------------
        if aux_state is not None:
            aux_state = aux_state  # 占位，兼容接口

        event_times = self.time_offset + event_times  # 所有事件时间整体右移（解决积分中 t=0 问题）
        event_times = torch.cat([torch.zeros(N, 1).to(event_times), event_times], dim=1)  # 加入起始时间 t₀=0
        input_mask = torch.cat([torch.ones(N, 1).to(input_mask), input_mask], dim=1)      # mask 同步插入 t₀=0

        # -----------------------------
        # 3. 反向序列积分（从最后一个事件向前推）。反向积分求概率是CNF中的理论。
        # -----------------------------
        for i in range(T):
            # 3.1 构建积分区间 [t0, t1]
            # - 要求该段前后两个时间点都有效，才执行积分
            t0 = event_times[:, -i - 1].mul(input_mask[:, -i - 1]).mul(input_mask[:, -i - 2]).reshape(N, 1).expand(N, i + 1).reshape(-1)
            t1 = event_times[:, -i - 2].mul(input_mask[:, -i - 1]).mul(input_mask[:, -i - 2]).reshape(N, 1).expand(N, i + 1).reshape(-1)

            # 3.2 初始化当前积分段的状态（位置 xs 和 log 概率 dlogps）
            if i == 0:
                xs = spatial_locations[:, -1].reshape(N, 1, D)
                dlogps = torch.zeros(N, 1).to(xs)
            else:
                xs = torch.cat([spatial_locations[:, -i - 1].reshape(N, 1, D), xs], dim=1)
                dlogps = torch.cat([torch.zeros(N, 1).to(xs), dlogps], dim=1)

            xs = xs.reshape(-1, D)
            dlogps = dlogps.reshape(-1)

            # 3.3 拼接辅助状态（如 h）并构造归一化函数（可选）
            norm_fn = None
            if aux_state is not None:
                D_a = aux_state.shape[-1]
                auxs = aux_state[:, -i - 1:, :].expand(N, i + 1, D_a).reshape(-1, D_a)
                inputs = [xs, auxs]
                norm_fn = max_rms_norm([a.shape for a in inputs])
                xs = torch.cat(inputs, dim=1)  # 输入变为 [x, h]

            # 3.4 使用 CNF 积分 [t0 → t1]：流动变换 + 累加对数雅可比项
            xs, dlogps = self.cnf.integrate(
                t0, t1, xs, dlogps,
                method="dopri5" if i < T - 1 and self.training else "dopri5",
                norm=norm_fn
            )

            xs, auxs = xs[:, :D], xs[:, D:]  # 拆分出积分后的位置与辅助变量

            # 3.5 如果当前不是第一段，还要加上瞬时跳跃流
            if i < T - 1:
                obs_x = spatial_locations[:, -i - 2].reshape(N, 1, D).expand(N, i + 1, D).reshape(-1, D)
                obs_t = event_times[:, -i - 2].reshape(N, 1).expand(N, i + 1).reshape(-1, 1)
                cond = torch.cat([obs_t, obs_x, auxs[:, -self.aux_dim:]], dim=1)  # 输入给 inst_flow 的条件变量
                xs, dlogps = self.inst_flow(xs, logpx=dlogps, cond=cond)

            # 3.6 恢复批量结构，mask 无效位置为 0
            xs = xs.reshape(N, i + 1, D)
            dlogps = dlogps.reshape(N, i + 1)
            dlogps = torch.where(input_mask[:, -i - 1:], dlogps, torch.zeros_like(dlogps))

        # -----------------------------
        # 4. 对积分结果执行标准正态 log 概率（用于复原 loss）
        # -----------------------------
        logpz = gaussian_loglik(xs, self.z_mean.expand_as(xs), self.z_logstd.expand_as(xs)).sum(-1)  # 对每个位置计算 log p(z)
        logpx = logpz - dlogps  # 利用流的可逆性转换回来：log p(x) = log p(z) - log|detJ|

        # -----------------------------
        # 5. 最终输出：仅保留有效事件部分
        # -----------------------------
        return torch.where(input_mask[:, 1:], logpx, torch.zeros_like(logpx))

    # 该函数提供了“给定时间 t 和上下文条件（如 h(t)）下，空间位置 x 的 log 概率密度”，作为模型在推理时计算空间部分似然的接口。
    # 在训练时候，应该是没有用到这部分。训练用了上面的CNF部分。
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
        构造一个时间 t 下的向量场函数 vecfield_fn，用于描述在隐变量空间中的 dx/dt。

        Args:
            t: scalar，当前时间点（标量）
            event_times: (T,) 历史事件时间序列
            spatial_locations: (T, D) 历史事件的空间位置序列
            aux_state: (T + 1, D_a) 每个时间点对应的辅助状态（如 h(t)），通常来源于 temporal 模块

        Returns:
            vecfield_fn: 函数形式，接受一个位置向量 (N, D)，输出该位置在时间 t 上的向量场值 dx/dt，shape 为 (N, D)

        说明：
        - 此函数输出的是一个“函数对象”vecfield_fn(t)，便于外部评估某时刻下，任意点的瞬时速度。
        - 核心用途是为 ODE 解算器（如 torchdiffeq）提供动力系统的定义：dx/dt = f(t, x)
        - 若提供 aux_state，则 f 还依赖于 h(t)，即 dx/dt = f(t, x, h(t))，是 CNF 中联合建模的扩展形式。

        ✅ 关键点：这是在“隐变量空间”上建模的流动，而非直接建模观测空间的 dx/dt。
        - spatial_locations 是原始观测位置，vecfield_fn 实际作用在其 latent 映射后的 x 上；
        - 这个向量场描述了隐变量空间中样本如何随时间移动，从而间接控制其概率密度变化；
        - 这是 CNF（连续归一化流）的核心思想，通过学习 dx/dt 实现可逆的密度变换。
        """

        T, D = spatial_locations.shape

        def vecfield_fn(s):
            bsz = s.shape[0]  # 输入位置个数（N）

            xs = s.reshape(bsz, D)
            if aux_state is not None:
                D_a = aux_state.shape[-1]
                auxs = aux_state[-1, :].reshape(1, D_a).expand(bsz, D_a)  # 使用最后一个 h(t)
                inputs = [xs, auxs]
                xs = torch.cat(inputs, dim=1)

            dx = self.cnf.func(t, xs)[:, :D]  # 只取前 D 维作为 dx/dt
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
