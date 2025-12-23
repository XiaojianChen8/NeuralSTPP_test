# Copyright (c) Facebook, Inc. and its affiliates.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint_adjoint as odeint

import diffeq_layers
from .basic import TemporalPointProcess


class IntensityODEFunc(nn.Module):
    """
    IntensityODEFunc 是一个专为神经时间点过程设计的联合微分模块，
    其作用是将强度函数 λ(t) 和隐藏状态 z(t) 的动力学建模整合为一个接口，
    供 ODE 解算器（如 torchdiffeq.odeint）使用。

    ✅ 主要目的：
    - 定义一个符合 ODE 解算器要求的 f(t, state) 接口；
    - 同时输出：
        dLambda/dt = λ(z(t))        # 强度 λ(t) 的积分项；
        dz/dt = f(z(t), t)          # 隐藏状态 z(t) 的连续演化；

    ✅ 输入输出说明：
    - 输入 state = (Lambda, z)，由 ODE solver 传入；
    - 输出 (dLambda/dt, dz/dt)，与 state 形状对应；
    - λ(t) 的计算基于隐藏状态的前 hdim 维，并通过 sigmoid 缩放以保证非负性与数值稳定性。

    ✅ 外部依赖组件：
    - dstate_fn：由 HiddenStateODEFuncList 提供，用于计算 dz/dt；
    - intensity_fn：神经网络结构 λ(z)，估计当前时刻的事件强度；
    """
    def __init__(self, 
                 hdim,           # int，隐藏状态 z(t) 的维度，仅前 hdim 维用于强度 λ(z) 计算
                 dstate_fn,      # Callable(t, z) → dz/dt，隐藏状态动力学函数，由 hidden_state_dynamics 提供
                 intensity_fn    # Callable(z) → λ，强度函数神经网络，输出 λ(z)
                ):
        super().__init__()
        self.hdim = hdim
        self.dstate_fn = dstate_fn
        self.intensity_fn = intensity_fn
    def forward(self, 
                t,              # float or Tensor，当前积分时间点，由 ODE solver 控制
                state           # Tuple[Tensor, Tensor]：联合状态 (Lambda(t), z(t))
                ):
        # 解包联合状态
        Lambda, tpp_state = state  # Lambda: shape [N]，z: shape [N, hdim]
        # 计算当前 λ(z(t))，形状为 [N]（一维向量），即积分项导数 dLambda/dt
        intensity = self.get_intensity(tpp_state).reshape(-1)
        # 计算隐藏状态的导数 dz/dt
        dzdt = self.dstate_fn(t, tpp_state)
        # 返回联合微分结果 (dLambda/dt, dz/dt)
        return intensity, dzdt
    def get_intensity(self, 
                      tpp_state   # Tensor [N, D]，完整隐藏状态向量
                     ):
        """
        从隐藏状态中提取前 hdim 维，用于估计当前 λ(t)。
        输出经 sigmoid 缩放，以控制数值范围和正值性：
            λ(z) = sigmoid(Linear(z) - 2.0) * 50
        """
        return torch.sigmoid(self.intensity_fn(tpp_state[..., :self.hdim]) - 2.0) * 50



class SplitHiddenStateODEFunc(nn.Module):

    def __init__(self, dstate_net, update_net):
        super().__init__()
        self.dstate_net = dstate_net
        self.update_net = update_net

    def forward(self, t, tpp_state):
        dstate = self.dstate_net(t, tpp_state)
        c, h = torch.split(tpp_state, tpp_state.shape[1] // 2, dim=1)
        dcdt, dhdt = torch.split(dstate, tpp_state.shape[1] // 2, dim=1)
        dcdt = dcdt - (dcdt * c).sum(dim=-1, keepdim=True) / (c * c).sum(dim=-1, keepdim=True) * c
        dhdt = -F.softplus(dhdt) * h
        return torch.cat([dcdt, dhdt], dim=1)

    def update_state(self, t, tpp_state, cond=None):
        if cond is not None:
            inputs = torch.cat([tpp_state, cond], dim=1)
        else:
            inputs = tpp_state

        upd_c, upd_h = torch.split(self.update_net(t, inputs), tpp_state.shape[1] // 2, dim=1)
        update = torch.cat([torch.zeros_like(upd_c), upd_h], dim=1)
        return tpp_state + update


class SimpleHiddenStateODEFunc(nn.Module):

    def __init__(self, dstate_net, update_net):
        super().__init__()
        self.dstate_net = dstate_net
        self.update_net = update_net

    def forward(self, t, tpp_state):
        return torch.tanh(self.dstate_net(t, tpp_state))

    def update_state(self, t, tpp_state, cond=None):
        if cond is not None:
            inputs = torch.cat([tpp_state, cond], dim=1)
        else:
            inputs = tpp_state
        return self.update_net(t, inputs)


class GRUHiddenStateODEFunc(nn.Module):

    def __init__(self, dstate_net, update_net):
        super().__init__()
        self.dstate_net = dstate_net
        self.update_net = update_net

    def forward(self, t, tpp_state):
        return self.dstate_net(t, tpp_state)

    def update_state(self, t, tpp_state, cond=None):
        if cond is None:
            bsz = tpp_state.shape[0]
            cond = torch.zeros(bsz, 0).to(tpp_state)

        return self.update_net(cond, tpp_state)


class HiddenStateODEFuncList(nn.Module):

    def __init__(self, *odefuncs):
        super().__init__()
        self.odefuncs = nn.ModuleList(odefuncs)

    def forward(self, t, tpp_state):
        states = torch.split(tpp_state, tpp_state.shape[-1] // len(self.odefuncs), dim=-1)
        ds = []
        for s, func in zip(states, self.odefuncs):
            ds.append(func(t, s))
        return torch.cat(ds, dim=-1)

    def update_state(self, t, tpp_state, cond=None):
        states = torch.split(tpp_state, tpp_state.shape[-1] // len(self.odefuncs), dim=-1)
        upds = []
        for s, func in zip(states, self.odefuncs):
            upds.append(func.update_state(t, s, cond))
        return torch.cat(upds, dim=-1)


# 定义神经时间点过程模型 NeuralPointProcess，用于建模事件时间序列中的 λ(t) 强度函数
# TemporalPointProcess是抽象类, 定义logprob函数接口
class NeuralPointProcess(TemporalPointProcess):

    # ---------- 定义支持的隐藏状态动力学模块类型 ----------
    # 每个模块类都接收两个输入神经网络：
    #   - dstate_net：用于建模连续演化 dz/dt 的微分网络（ODE）
    #   - update_net：用于事件跳跃时刻的状态更新 z 的网络
    # 每种类型对应不同的 forward/update_state 实现风格：

    dynamics_dict = {
        # split：将隐藏状态 z 显式拆分为 [c, h] 两部分：
        #   - forward(): 对 c 进行正交方向更新，对 h 添加 softplus 抑制，返回 dz/dt
        #   - update_state(): 仅更新 h，保持 c 不变，适用于控制记忆+反应的组合状态。
        #   - 是通过z_new = z_old + Δz实现最后的更新，Δz=映射(z_old)
        "split": SplitHiddenStateODEFunc,

        # simple：直接将 dz/dt = tanh(dstate_net(t, z))，表示单路径演化
        #   - update_state(): 通过简单神经网络生成 z进行替换 并加和，适合常规建模
        #   - 是通过z_new = 映射(z_old) 实现最后的更新
        "simple": SimpleHiddenStateODEFunc,

        # gru：forward 返回 dz/dt，但 update_state 使用 GRU 单元更新 z(t)
        #   - 更适用于时间序列记忆建模
        #   - 是通过z_new = 映射(z_old) 实现最后的更新
        "gru": GRUHiddenStateODEFunc
    }

    def __init__(self, cond_dim=0, hidden_dims=[64, 64, 64], cond=False, style="split",
                 actfn="softplus", hdim=None, separate=1, tol=1e-6, otreg_strength=0.1):
        super().__init__()

        # ---------- 1. 基础配置 ----------

        # ---------- 1-1. 条件输入控制 ----------
        # cond 表示是否启用条件变量（如空间位置信息）作为时间建模 λ(t) 的附加输入
        # cond_dim 是条件变量的维度（例如二维位置 (x, y) 则为 2）
        # 如果不启用条件建模（cond=False），则将 cond_dim 设为 0，避免在网络中拼接无用信息
        # 后续在构建 update_net 时，会根据 cond_dim 决定是否将条件变量与隐藏状态拼接作为输入
        # 适用于建模 λ(t | x) 这类条件时间点过程
        if not cond:
            cond_dim = 0  # 如果不使用条件，设置为空（输入只含隐藏状态）
        self.cond = cond
        self.cond_dim = cond_dim

        # ---------- 1-2. 隐藏状态配置 ----------
        self.hdim = hidden_dims[0] if hdim is None else hdim  # 隐藏状态维度，默认取第一层隐藏单元数
        assert self.hdim % 2 == 0  # 要求隐藏状态维度为偶数，便于在 split 模式下将状态拆分成两部分分别更新（如 h = [h1, h2]），
                                   # 常用于构建多分支的动力学网络结构（如控制/记忆通道分离等）

        # 初始化隐藏状态向量（可学习参数），用于时间积分的起点 h(t₀)
        self._init_state = nn.Parameter(torch.randn(hidden_dims[0]) / math.sqrt(hidden_dims[0]))

        # ---------- 2. 构造隐藏状态动力学模块 ----------
        # dynamics 是多个“状态动力学子模块”的集合，其数量由 separate 控制：
        # - 如果 separate=1（最常见），则对整个隐藏状态向量统一建模；
        # - 如果 separate>1，则将隐藏状态拆成多个子块，分别建模各自的演化过程。

        # 每个 dynamics[i] 表示一个子块的“状态演化模块”，由以下两个子网络构成：
        # - dstate_net：由 construct_diffeqnet 构建，用于建模连续时间下的演化速度 dz/dt；
        #               它仅输出一个中间结果，并不能直接作为 f(t,z) 使用；
        # - update_net：用于在事件发生时对状态 z 进行跳跃式更新，表示 Δz 或状态转移；
        #               它根据当前状态和条件变量（如空间位置）产生瞬时更新量。

        # 这两个网络通过 self.dynamics_dict[style]（如 SplitHiddenStateODEFunc）打包成一个真正的“动力学模块”，
        # 该模块定义了 forward(t, z) 接口，可被 odeint 用作 f(t, z)；
        # 同时还支持事件触发的 update_state(t, z, cond)，用于跳跃更新。

        # 注意：
        # - 若 style 为 "split"，则 update_net 输入为 [z, cond]，输出 Δz，更新规则为 z_new = z_old + Δz；
        # - 若 style 为 "simple"，也使用 [z, cond] 作为输入，但直接输出新状态 z_new; 
        # - 若 style 为 "gru"，则使用 GRUCell(cond, z) 结构，输出 z_new = GRU(z_old, cond)。

        # dynamics 的每个元素即为一个最终可供 ODE 解算器使用的动力学模块 f(t, z)



        dynamics = []
        for i in range(separate):
            dstate_net = construct_diffeqnet(
                hidden_dims[0] // separate, #input_dim: 输入维度，通常是隐藏状态 z(t) 的维度。
                hidden_dims[1:], # hidden_dim 隐藏层维度列表，如 [64, 64] 表示两层隐藏层,每层神经单元数量为64
                hidden_dims[0] // separate, #output_dim: 输出维度，一般等于状态导数的维度，即 dz/dt 的维度。
                time_dependent=False, #f(z,t)是否包含t
                actfn=actfn, #激活函数
                zero_init=True #权重是否归一化
            )
            if style in ["split", "simple"]:
                update_net = construct_diffeqnet(
                    hidden_dims[0] // separate + cond_dim, #input_dim: 输入维度，通常是隐藏状态 z(t) 的维度。
                    hidden_dims[1:],  #hidden_dim 隐藏层维度列表，如 [64, 64] 表示两层隐藏层,每层神经单元数量为64
                    hidden_dims[0] // separate, #output_dim: 输出维度，一般等于状态导数的维度，即 dz/dt 的维度。
                    time_dependent=False, #f(z,t)是否包含t
                    actfn="celu", #激活函数
                    gated=True, #是否使用gated_linear代替一般linear
                    zero_init=False #权重是否归一化
                )
            elif style == "gru":
                # GRUCell 用于每个时间点更新隐藏状态：
                # 输入维度为 cond_dim，输出（隐藏状态）维度为 hidden_dims[0] // separate
                # 被用于 style="gru" 模式下，作为隐藏状态更新模块。
                # GRUCell 是离散更新模块（非 ODE）：不通过积分，而是基于 cond 和 tpp_state 直接计算新状态
                update_net = nn.GRUCell(cond_dim, hidden_dims[0] // separate)

            dynamics.append(self.dynamics_dict[style](dstate_net, update_net))
        self.hidden_state_dynamics = HiddenStateODEFuncList(*dynamics)


        # ---------- 3. 构造 λ(t) 强度函数模块 ----------
        # 将隐状态z映射会λ(z)
        intensity_net = nn.Sequential(
            nn.Linear(self.hdim, self.hdim * 4),
            nn.Softplus(),
            nn.Linear(self.hdim * 4, 1),
        )
        
        # intensity_odefunc：联合建模 λ(t) 与 dz/dt 的微分函数接口，供 ODE 解算器调用
        intensity_odefunc = IntensityODEFunc(
            self.hdim,                     # hdim：用于计算 λ(z) 的隐藏状态维度（取前 hdim 维）
            self.hidden_state_dynamics,   # dstate_fn：隐藏状态微分函数 dz/dt，由 hidden_state_dynamics 提供
            intensity_net                 # intensity_fn：强度函数网络 λ(z)，由 MLP 构成
        )

        # ---------- 4. ODE 求解器----------
        # 即实现基于intensity_odefunc的积分。指的注意的是，这里积分是处理f连续情况的。本质上和odeint一致。不连续出后续通过循环相加处理。
        # ---------------------- TimeVariableODE vs odeint 说明 ----------------------
        #
        # 本模块封装自 torchdiffeq.odeint，用于多变量联合积分，如 (Λ, z)。
        # 它与 odeint 本质一样，都是对用户提供的动力学函数 f(t, x) 进行积分，
        # 用于计算状态在 [t0, t1] 区间内的演化轨迹。
        #
        # ✅ 相同点：
        # - 两者最终结果都是根据 dx/dt = f(t, x) 积分得到 x(t)。
        # - TimeVariableODE 内部也调用了 odeint 实现积分。
        #
        # ⚙️ 不同点（TimeVariableODE 相较于 odeint 的扩展）：
        # - 支持联合状态变量（如 (Λ, z)）的多通道同时演化；
        # - 自动将 [t0, t1] 时间段映射为标准区间 [0, 1]，便于统一建模；
        # - 返回多个变量轨迹（如 λ(t), z(t)）而非单个张量；
        # - 增加能量正则项 ∫‖dx/dt‖² dt，用于约束轨迹光滑；
        # - 通常配合事件驱动循环，在多个子区间中多次调用 integrate 实现不连续积分。
        #
        # ✅ integrate(t0, t1, state, nlinspace=n) 输出：
        # - 输入 state 形如 (Λ, z)
        # - 返回 (trajectory_of_Λ, trajectory_of_z)，每个形状为 (n+1, N, D)
        # ----------------------------------------------------------------------------
        self.ode_solver = TimeVariableODE(
            intensity_odefunc, atol=tol, rtol=tol, energy_regularization=otreg_strength
        )

    # ---------- 函数功能1: 计算事件时间序列的 log-likelihood ----------
    # spatiotemporal在计算temporal loss时候又编写了代码。其实可以直接调用这里的。
    def logprob(self, event_times, spatial_locations, input_mask, t0, t1):
        intensities, Lambda, _ = self.integrate_lambda(event_times, spatial_locations, input_mask, t0, t1)
        log_intensities = torch.log(intensities + 1e-8)
        log_intensities = torch.where(input_mask.bool(), log_intensities, torch.zeros_like(log_intensities))
        logprob = torch.sum(log_intensities, dim=1) - Lambda  # ∑ log λ(ti) - ∫ λ(t)dt
        return logprob

    # ---------- 函数功能2: 根据当前隐藏状态获取 λ(t) ----------
    # get_intensity: 提供统一接口用于获取当前状态下的 λ(t) 强度值。
    # 本质是将 self.ode_solver.func.get_intensity(state) 封装为简洁入口，
    # 便于主模型、外部模块、训练代码访问强度函数而不暴露底层结构。
    #
    # 在训练或推理代码中，如果我们拿到某个隐藏状态 h(t)，
    # 就可以用该接口方便地计算强度：
    #    lambda_val = self.get_intensity(h)

    def get_intensity(self, state):
        return self.ode_solver.func.get_intensity(state)

    # ---------- 函数功能1-1: 积分计算 ∫λ(t)dt，并输出 λ(tᵢ) 和隐藏状态 ----------
    # integrate_lambda：计算 λ(t) 的强度值与积分值，并输出隐藏状态轨迹
    #
    # 功能说明：
    # - 输入一组事件时间序列和（可选的）空间条件变量；
    # - 使用 ODE 解算器在每个事件时间区间 [t₀, tᵢ] 上进行积分；
    # - 输出每个事件的 λ(tᵢ)，整个序列的 ∫λ(t)dt，以及每段积分前的隐藏状态序列。
    #
    # 输出：
    # intensities:  # 每个有效事件的 λ(t) 强度值
    # tensor([
    #     [λ₁₁, λ₁₂, 0.0],     # 第1条轨迹，最后位置为 padding
    #     [λ₂₁, λ₂₂, λ₂₃],     # 第2条轨迹
    # ])  # shape: (2, 3)
    #
    # Lambda:  # 每条轨迹的积分项 ∫λ(t)dt
    # tensor([Λ₁, Λ₂])  # shape: (2,)
    #
    # prejump_hidden_states:  # 每段积分区间产生的隐藏状态（nlinspace=1 时）
    # tensor([
    #     [[...], [...], [...], [...]],   # 第1条轨迹，共输出 3 段积分 + t1 补段 = 4 段隐藏状态
    #     [[...], [...], [...], [...]]    # 第2条轨迹，同样输出 4 段（包含最终段）
    # ])  # shape: (2, T + 1, D)，其中 D 为隐藏状态维度

    def integrate_lambda(
        event_times,            # (N, T) 每个样本的事件时间序列（按时间排序）
        spatial_location,       # (N, T, D) 每个事件的空间条件变量，如 (x, y) 坐标，可为 None
        input_mask,             # (N, T) 掩码标记，有效事件位置为 1，padding 为 0
        t0,                     # (N,) 或 (1,) 初始时间 t₀，可为常量或每个样本不同
        t1,                     # (N,) 或 (1,) 最终积分时间 t₁（可为 None 表示不再延续积分）
        nlinspace=1             # 每个时间段内的积分采样点数，用于控制积分精度（≥1）
    ):

        # ---------- 初始化 ----------
        N, T = event_times.shape
        if not self.cond:
            spatial_location = None
        if input_mask is None:
            input_mask = torch.ones_like(event_times)
        input_mask = input_mask.bool()

        # 初始状态：(λ=0, h₀)
        init_state = self._init_state[None].expand(N, -1)
        state = (torch.zeros(N).to(init_state), init_state)
        t0 = torch.tensor(t0).expand(N).to(event_times) if not torch.is_tensor(t0) else t0.expand(N).to(event_times)

        self.ode_solver.nfe = 0
        intensities = []
        prejump_hidden_states = []

        # ---------- 循环处理每个事件 ----------
        for i in range(T):
            # [步骤1] 当前事件时间：若被 mask 掉，则保持上一个 t0
            t1_i = torch.where(input_mask[:, i], event_times[:, i], t0)

            # [步骤2] 调用 ODE 解算器积分 λ(t) 和 h(t)
            state_traj = self.ode_solver.integrate(t0, t1_i, state, nlinspace=nlinspace, method="dopri5")

            # [步骤3] 获取积分轨迹中的隐藏状态序列
            hiddens = state_traj[1][1:] if i > 0 else state_traj[1]
            hiddens = torch.where(input_mask[:, i].reshape(1, -1, 1), hiddens, torch.zeros_like(hiddens))
            prejump_hidden_states.append(hiddens)

            # [步骤4] 更新 λ 累加值 + 当前时刻的隐藏状态
            state = tuple(s[-1] for s in state_traj)
            Lambda, tpp_state = state
            intensities.append(self.get_intensity(tpp_state).reshape(-1))

            # [步骤5] 若有后续事件，更新隐藏状态 h(ti+)（使用空间信息）
            if i < T - 1 or t1 is not None:
                cond = spatial_location[:, i] if spatial_location is not None else None
                updated_tpp_state = self.hidden_state_dynamics.update_state(event_times[:, i], tpp_state, cond=cond)
                tpp_state = torch.where(input_mask[:, i].reshape(-1, 1), updated_tpp_state, tpp_state)
                state = (Lambda, tpp_state)

            # [步骤6] 本次事件作为下次积分的起点
            t0 = torch.where(input_mask[:, i], event_times[:, i], t0)

        # ---------- 最后区间 [t_last, t₁] 的积分（若设置） ----------
        if t1 is not None:
            t1 = torch.tensor(t1).expand(N).to(event_times) if not torch.is_tensor(t1) else t1.expand(N).to(event_times)
            state_traj = self.ode_solver.integrate(t0, t1, state, nlinspace=nlinspace, method="dopri5")
            prejump_hidden_states.append(state_traj[1][1:])
            state = tuple(s[-1] for s in state_traj)

        # ---------- 聚合输出 ----------
        Lambda, _ = state
        intensities = torch.stack(intensities, dim=1)  # shape: (N, T)
        prejump_hidden_states = torch.cat(prejump_hidden_states, dim=0).transpose(0, 1)  # shape: (N, T*nlinspace, D)
        return intensities, Lambda, prejump_hidden_states




ACTFNS = {
    "softplus": lambda dim: diffeq_layers.diffeq_wrapper(nn.Softplus()),
    "swish": lambda dim: diffeq_layers.diffeq_wrapper(Swish(dim)),
    "celu": lambda dim: diffeq_layers.diffeq_wrapper(nn.CELU()),
    "relu": lambda dim: diffeq_layers.diffeq_wrapper(nn.ReLU(inplace=True))
}


def construct_diffeqnet(input_dim, 
                        hidden_dims, 
                        output_dim, 
                        time_dependent=False, 
                        actfn="softplus", 
                        zero_init=False, 
                        gated=False):
    
    """
    构建一个用于神经微分建模的神经网络模块，可作为 dz/dt = f(z(t),t) 中的 f。
    通常用于神经 ODE、CNF（连续正态化流）等模型中构建右端函数。

    参数：
    - input_dim: 输入维度，通常是隐藏状态 z(t) 的维度，或包含条件变量后的维度。
    - hidden_dims: 隐藏层维度列表，如 [64, 64] 表示两层隐藏层,每层神经单元数量为64
    - output_dim: 输出维度，一般等于状态导数的维度，即 dz/dt 的维度。
    - time_dependent: 是否为时间相关 ODE。如果为 True，网络输入将包含时间 t。
                     对应 dz/dt = f(z, t)；若 False，则为 dz/dt = f(z)。
    - actfn: 激活函数名称。支持 "softplus", "swish", "relu", "celu"。
    - zero_init: 若为 True，最后一层线性层权重与偏置初始化为零。常用于稳定初始化。
    - gated: 是否使用门控线性层（GatedLinear），可用于控制隐藏状态更新幅度。

    返回：
    - diffeqnet: 一个按序堆叠的神经微分模块（SequentialDiffEq），可直接用于 ODE 函数构造。
                 通常作为 ODEFunc 中的 dstate_net 或 update_net 调用。
    """

    # 选择线性层的类型：
    # - IgnoreLinear: 忽略时间（不拼接 t）, 来自diffeq_layers的basic中。
    # y = W_1*x
    # - ConcatLinear_v2: 若 time_dependent=False，将 t 拼接进输入 z。
    # y = W_1·x + b_1 + W_2·t
    linear_fn = diffeq_layers.IgnoreLinear if time_dependent else diffeq_layers.ConcatLinear_v2

    # 若开启 gated，则使用门控线性层（GatedLinear）覆盖默认线性层. 此时，无论是否时间依赖，结构都是一样的。
    # y = W₁x · sigmoid(W₂x)
    if gated:
        linear_fn = GatedLinear
 

    ######### 多层情况下的构造
    layers = []
    if len(hidden_dims) > 0:
        dims = [input_dim] + list(hidden_dims)
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers.append(linear_fn(d_in, d_out))     # 1 线性层（时间拼接或门控）
            layers.append(ActNorm(d_out))             # 2 激活归一化（ActNorm）
            if not gated:
                layers.append(ACTFNS[actfn](d_out))   # 3 激活函数（如 softplus / swish / celu）

        layers.append(linear_fn(hidden_dims[-1], output_dim))  # 4 输出层（无激活）
    else:
        # 若无隐藏层，直接用前面定义好的linear_fn线性映射
        layers.append(linear_fn(input_dim, output_dim))
    '''
    上述模型的示例图
    假设：input_dim = 32, hidden_dims = [64, 64], output_dim = 32
    === 非门控情况（gated=False）===
    Input(32)
      → Linear(32→64)
      → ActNorm(64)
      → Softplus
      → Linear(64→64)
      → ActNorm(64)
      → Softplus
      → Linear(64→32) ← 无激活输出层

    === 门控情况（gated=True）===
    Input(32)
      → GatedLinear(32→64)
      → ActNorm(64)
      → GatedLinear(64→64)
      → ActNorm(64)
      → GatedLinear(64→32) ← 无激活输出层（默认无激活）

    说明：
    - 每一层输出都会成为下一层的输入；
    - ActNorm 用于归一化稳定训练；
    - gated 模式下使用 GatedLinear 替代 Linear+Activation；
    - 若 zero_init=True，最后一层 Linear 的参数初始化为全 0；
    - 若 hidden_dims=[]，则直接构建 Linear(input_dim → output_dim) 单层网络；
    '''

    # 若设置 zero_init=True，对输出层进行零初始化，常用于 CNF/ODE 初期数值稳定性
    # ---------------------------------------------------------------
    # 输出层形式为：y = W·x + b
    # 若设置：
    #     W = 0, b = 0
    # 则初始输出为：
    #     y = 0
    #
    # 表示初始时刻导数为 0，即 dz/dt = 0，系统保持静止
    # 有助于：
    # - 避免训练初期轨迹剧烈跳动
    # - 保持 ODE 数值解的稳定性
    # - 提高 CNF/Neural ODE 等模型的训练收敛性
    # ---------------------------------------------------------------
    if zero_init:
        for m in layers[-1].modules():
            if isinstance(m, nn.Linear):
                m.weight.data.fill_(0)
                if m.bias is not None:
                    m.bias.data.fill_(0)


    # SequentialDiffEq来自diffeq_layers.containers
    # 简单总结就是：1.改变了接口为(x,t)而不是x。2. 整合成一个端对端输出网络，而不是layers那样的list

    # SequentialDiffEq 是一个用于构建微分神经网络的模块容器，专门用于神经微分方程（Neural ODE）建模。
    # 与标准 nn.Sequential 不同，SequentialDiffEq 明确要求每一层的 forward 接口为：
    #     layer(t, x)
    # 即每一层都必须接受时间变量 t，即使该层实际内部不使用 t。
    # 这是为了兼容 ODE 求解器（如 odeint），因为 ODE 的动力学函数必须定义为 f(t, x) 的形式。
    # 内部通过 diffeq_wrapper 包装每一层，以确保符合 f(t, x) 接口规范。
    # diffeq_wrapper会根据本身layer是否含有t进行对应修改，如果time_dependent=False的，增加接口t；如果True，则不改变。
 
    diffeqnet = diffeq_layers.SequentialDiffEq(*layers)
    # *layers 表示将 layer 列表中的每一层单独作为位置参数传入
    # 例如：SequentialDiffEq(*[A, B, C]) 等价于 SequentialDiffEq(A, B, C)

    return diffeqnet



class Sine(nn.Module):

    def forward(self, x):
        return torch.sin(x)


class Swish(nn.Module):

    def __init__(self, dim=1):
        super().__init__()
        self.beta = nn.Parameter(torch.tensor([0.5] * dim))

    def forward(self, x):
        return (x * torch.sigmoid_(x * F.softplus(self.beta)))

    def extra_repr(self):
        return f'{self.beta.nelement()}'


class GatedLinear(nn.Module):
    """
    门控线性层（Gated Linear Layer）

    功能：
    - 在标准线性变换基础上，引入一个门控机制，对输出进行逐元素缩放；
    - 每一维输出被一个 [0, 1] 范围的 sigmoidal gate 动态控制，增强模型对不同特征通道的表达能力；
    - 常用于 ODE 更新网络或状态更新中，提供更稳定、可控的流动建模。

    数学表达：
        y = Linear(x) * sigmoid(Gate(x))
    结构说明：
    - self.linear：标准线性层 W₁x + b₁
    - self.gate：门控层 W₂x + b₂，经过 sigmoid 激活生成控制权重
    """
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)  # 主分支线性变换
        self.gate = nn.Linear(in_features, out_features)    # 门控权重生成分支
    def forward(self, x):
        # 输出 = 主分支 * gate权重（范围在 0~1）
        return self.linear(x) * torch.sigmoid(self.gate(x))



class TimeVariableODE(nn.Module):

    start_time = 0.0
    end_time = 1.0

    def __init__(self, func, atol=1e-6, rtol=1e-6, method="dopri5", energy_regularization=0.01):
        super().__init__()
        self.func = func
        self.atol = atol
        self.rtol = rtol
        self.method = method
        self.energy_regularization = energy_regularization
        self.nfe = 0

    def integrate(self, t0, t1, x0, nlinspace=1, method=None):
        assert nlinspace > 0
        method = method or self.method

        solution = odeint(
            self,
            (t0, t1, torch.zeros(1).to(x0[0]), *x0),
            torch.linspace(self.start_time, self.end_time, nlinspace + 1).to(t0),
            rtol=self.rtol,
            atol=self.atol,
            method=method,
        )
        _, _, energy, *xs = solution
        reg = energy * self.energy_regularization
        return WrapRegularization.apply(reg, *xs)

    def forward(self, s, state):
        """Solves the same dynamics but uses a dummy variable that always integrates [0, 1]."""
        self.nfe += 1
        t0, t1, _, *x = state

        ratio = (t1 - t0) / (self.end_time - self.start_time)
        t = (s - self.start_time) * ratio + t0

        with torch.enable_grad():
            x = tuple(x_.requires_grad_(True) for x_ in x)
            dx = self.func(t, x)
            dx = tuple(dx_ * ratio.reshape(-1, *([1] * (dx_.ndim - 1))) for dx_ in dx)

            d_energy = sum(torch.sum(dx_ * dx_) for dx_ in dx) / sum(x_.numel() for x_ in x)

        if not self.training:
            dx = tuple(dx_.detach() for dx_ in dx)

        return tuple([torch.zeros_like(t0), torch.zeros_like(t1), d_energy, *dx])

    def extra_repr(self):
        return f"method={self.method}, atol={self.atol}, rtol={self.rtol}, energy={self.energy_regularization}"


class WrapRegularization(torch.autograd.Function):

    @staticmethod
    def forward(ctx, reg, *x):
        ctx.save_for_backward(reg)
        return x

    @staticmethod
    def backward(ctx, *grad_x):
        reg, = ctx.saved_variables
        return (torch.ones_like(reg), *grad_x)


def rms_norm(tensor):
    return tensor.pow(2).mean().sqrt()


def max_rms_norm(shapes):
    def _norm(tensor):
        total = 0
        out = []
        for shape in shapes:
            next_total = total + shape.numel()
            out.append(rms_norm(tensor[total:next_total]))
            total = next_total
        assert total == tensor.numel(), "Shapes do not total to the full size of the tensor."
        return max(out)
    return _norm


class ActNorm(nn.Module):

    def __init__(self, num_features, init_scale=1.0):
        super(ActNorm, self).__init__()
        self.num_features = num_features
        self.weight = nn.Parameter(torch.Tensor(num_features))
        self.bias = nn.Parameter(torch.Tensor(num_features))
        self.init_scale = init_scale
        self.register_buffer('initialized', torch.tensor(0))

    def forward(self, x):
        if not self.initialized:
            with torch.no_grad():
                # compute batch statistics
                x_ = x.reshape(-1, x.shape[-1])
                batch_mean = torch.mean(x_, dim=0)
                batch_var = torch.var(x_, dim=0)

                # for numerical issues
                batch_var = torch.max(batch_var, torch.tensor(0.2).to(batch_var))

                self.bias.data.copy_(-batch_mean)
                self.weight.data.copy_(-0.5 * torch.log(batch_var) + math.log(self.init_scale))
                self.initialized.fill_(1)

        bias = self.bias.expand_as(x)
        weight = self.weight.expand_as(x)

        # y = (x + bias) * torch.exp(weight)
        y = (x + bias) * F.softplus(weight)

        return y

    def __repr__(self):
        return ('{name}({num_features})'.format(name=self.__class__.__name__, **self.__dict__))
