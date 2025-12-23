# Copyright (c) Facebook, Inc. and its affiliates.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint_adjoint as odeint

import diffeq_layers
from .basic import TemporalPointProcess


class IntensityODEFunc(nn.Module):

    def __init__(self, hdim, dstate_fn, intensity_fn):
        """
        初始化联合微分方程函数。
        
        参数:
            hdim (int): 用于计算强度的核心维度 (例如 16)。
            dstate_fn (nn.Module): 状态演化函数 (即之前的 GRUHiddenStateODEFunc)。
                                   它负责计算 dh/dt。
            intensity_fn (nn.Module): 强度映射网络 (MLP)。
                                      它负责把 h(t) 映射成一个标量数值。
        """
        super().__init__()
        self.hdim = hdim
        self.dstate_fn = dstate_fn
        self.intensity_fn = intensity_fn

    def forward(self, t, state):
        """
        [核心] 定义联合导数。
        
        ODE 求解器传入的 'state' 是一个元组，包含两个变量：
        state = (Lambda, tpp_state)
          - Lambda: 当前时刻的累积强度 (标量)。
          - tpp_state: 当前时刻的隐藏状态 h(t) (向量)。
        
        返回值也是一个元组，代表这两个变量的导数：
        return (dLambda/dt, dh/dt)
        """

        # 1. 解包当前状态
        Lambda, tpp_state = state
        # 2. 计算当前时刻的瞬时强度 λ(t)
        # 根据微积分基本定理：累积强度的导数 dLambda/dt 就是瞬时强度 λ(t)。
        intensity = self.get_intensity(tpp_state).reshape(-1)

        # 3. 计算隐藏状态的导数 dh/dt
        # 调用之前定义的 dstate_fn (如 GRUHiddenStateODEFunc.forward)
        d_tpp_state = self.dstate_fn(t, tpp_state)
        return intensity, d_tpp_state

    def get_intensity(self, tpp_state):
        """
        计算瞬时强度 λ(t)。这是炼丹技巧。
        """
        # 1. 切片: 只取前 hdim 维 (例如前16维)
        # 2. 映射: 通过 MLP 得到原始分数
        # 3. 激活: 
        #    - sigmoid: 压缩到 (0, 1)
        #    - * 50: 扩大范围到 (0, 50)，限制了最大强度不超过 50。
        #    - - 2.0: 偏置初始化技巧，使初始强度较小。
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
    """
    该类定义了时间点过程（TPP）中隐藏状态 h(t) 的两种演化方式：
    1. 连续漂移 (Continuous Drift)：在两个事件之间，由 ODE 控制自然演化。
    2. 离散跳跃 (Discrete Jump)：在事件发生瞬间，由 GRUCell 控制突变。
    """
    def __init__(self, dstate_net, update_net):
        super().__init__()
        # dstate_net: 用于计算连续导数 dh/dt 的网络 (MLP)。
        self.dstate_net = dstate_net
        # update_net: 用于计算瞬间更新 h_new 的网络 (GRUCell)。
        self.update_net = update_net

    def forward(self, t, tpp_state):
        """
        [核心功能]：定义连续时间段内的微分方程 f(t, h) = dh/dt。
        
        [为什么要用 forward？]
        这是 torchdiffeq (ODE求解器) 的硬性接口要求。
        - 求解器 (odeint) 在积分过程中，会自动调用传入 Module 的 forward 函数。
        - 求解器会询问：“在时间点 t，状态是 tpp_state，请告诉我这一瞬间状态的变化率(导数)是多少？”
        - 这个函数必须返回导数，以便求解器计算下一刻的状态。
        
        参数:
            t: 当前时间点 (由 ODE solver 自动传入)。
            tpp_state: 当前隐藏状态 h(t)。
        返回:
            dh/dt: 状态随时间的变化率。
        """
        # 调用 MLP 网络计算导数。
        # 例如：状态 h 在没有事件发生时可能会自然衰减，dstate_net 就负责拟合这个衰减规律。
        return self.dstate_net(t, tpp_state)

    def update_state(self, t, tpp_state, cond=None):
        """
        [辅助功能]：定义事件发生瞬间的状态突变 (Jump)。
        
        [它有什么用？]
        ODE 求解器只能处理连续变化，无法处理“突变”。
        当一个新的地震事件到来时，我们需要暂停 ODE，手动调用这个函数来融合新信息。
        它负责逻辑： h(t+) = GRUCell(新事件位置, h(t-))
        
        参数:
            t: 事件时间 (GRUCell 本身不直接用它，但为了接口统一保留)。
            tpp_state: 事件发生前的旧状态 h(t-)。
            cond: 条件特征，这里指当前地震的空间坐标 (经纬度)。
        返回:
            h_new: 融合了新事件信息后的新状态 h(t+)。
        """
        if cond is None:
            bsz = tpp_state.shape[0]
            cond = torch.zeros(bsz, 0).to(tpp_state)
        # 使用 GRU 单元进行一次离散更新。
        # 只有在事件发生的那一刻，才会执行这行代码。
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


### 我现在针对earthquake数据，调用的JumpCNF来理解这个模型。备注考虑到了其中参数的设置，从而帮助我直观的理解。
### Snippet 1指的是earthquake调用代码时候，运行的函数。见own_test_simple.ipynb
class NeuralPointProcess(TemporalPointProcess):

    dynamics_dict = {
        "split": SplitHiddenStateODEFunc,
        "simple": SimpleHiddenStateODEFunc,
        "gru": GRUHiddenStateODEFunc,
    }

    def __init__(self, 
                 # ================== 参数定义与解释 ==================
                 
                 # 1. cond_dim (条件维度)
                 # 一般含义: 外部条件数据的维度，通常指空间坐标(x,y)。
                 # 参数逻辑: 0 表示无条件；>0 表示有条件输入。
                 # ★ 当前运行值: 2
                 #   推导: Snippet 1 中 x_dim=2，Snippet 2 中 SharedHiddenStateSpatiotemporalModel 传入 dim=2。
                 cond_dim=0,
                 
                 # 2. hidden_dims (隐藏层结构)
                 # 一般含义: 定义 TPP 网络各层的维度列表。列表第一个元素通常决定状态向量的总大小。
                 # 参数逻辑: [d1, d2, ...] 表示网络层级。
                 # ★ 当前运行值: [32, 32]
                 #   推导: Snippet 1 中 args.tpp_hdims="32-32"，Snippet 2 解析后传入。
                 #.  这表示h_t的输入和输出维度都是32，中间隐藏层只有一层，维数是32
                 hidden_dims=[64, 64, 64],
                 
                 # 3. cond (是否条件化)
                 # 一般含义: 决定时间过程是否受空间位置影响（联合建模 vs 独立建模）。
                 # 参数逻辑: True=时空耦合 (λ(t|x))；False=仅时间建模 (λ(t))。
                 # ★ 当前运行值: True
                 #   推导: Snippet 1 中 args.tpp_cond=True。
                 cond=False,
                 
                 # 4. style (建模风格)
                 # 一般含义: 决定隐藏状态如何随时间演化以及如何在事件发生时更新。
                 # 参数逻辑: 
                 #   - "gru": 使用 GRU 单元在事件点更新状态 (经典 RNN 变体)。
                 #   - "split": 使用自定义的解耦更新逻辑。
                 # ★ 当前运行值: "gru"
                 #   推导: Snippet 1 中 args.tpp_style="gru"。
                 style="split",
                 
                 # 5. actfn (激活函数)
                 # 一般含义: 神经网络内部使用的非线性激活函数。
                 # ★ 当前运行值: "softplus"
                 #   推导: Snippet 1 中 args.tpp_actfn="softplus"。
                 actfn="softplus",
                 
                 # 6. hdim (强度计算核心维度)
                 # 一般含义: 真正用于计算强度 λ(t) 的子状态维度。通常是状态向量总维度的一半。
                 # ★ 当前运行值: 16
                 #   推导: Snippet 2 中传入 hdim = tpp_hidden_dims[0] // 2 = 32 // 2 = 16。
                 hdim=None,
                 
                 # 7. separate (状态分离度)
                 # 一般含义: 决定系统内部维护几个独立的微分方程流。
                 # 参数逻辑:
                 #   - 1: 对应 share_hidden=True，时空共享同一个状态向量，紧密耦合。
                 #   - 2: 对应 share_hidden=False，维护两个状态（可能一个给空间，一个给时间）。
                 # ★ 当前运行值: 1
                 #   推导: Snippet 1 中 args.share_hidden=True -> Snippet 2 逻辑中 separate 设为 1。
                 separate=1,
                 
                 # 8. tol (ODE 容差)
                 # 一般含义: 控制 ODE 求解器的数值精度。
                 # ★ 当前运行值: 1e-4
                 #   推导: Snippet 1 中 args.tol=1e-4。
                 tol=1e-6,
                 
                 # 9. otreg_strength (正则化强度)
                 # 一般含义: 最优传输正则化权重，防止轨迹震荡。
                 # ★ 当前运行值: 1e-4
                 #   推导: Snippet 1 中 args.tpp_otreg_strength=1e-4。
                 otreg_strength=0.1
                 ):
        super().__init__()
        
        # ==== 逻辑处理 ====
        # 如果 cond 为 False，强制将条件维度设为 0，忽略输入。
        # ★ 当前: cond=True, cond_dim=2，此 if 不执行。
        if not cond:
            cond_dim = 0
        self.cond = cond
        self.cond_dim = cond_dim
        
        # 确定核心维度 hdim。
        # Snippet 2 显式传入了 hdim (16)，所以这里 self.hdim = 16。
        # 注意：虽然 hidden_dims[0] 是 32，但用于强度投影的只有 16 维。
        self.hdim = hidden_dims[0] if hdim is None else hdim
        assert self.hdim % 2 == 0 # 校验维度必须是偶数
        
        # 初始化起始状态向量 (Initial State Parameter)
        # 这是一个可学习的参数，代表序列开始前 (t=0) 的隐状态。
        # 大小为 hidden_dims[0] (即 32)。
        # 注意：这里用的是 32，而 self.hdim 是 16。说明状态向量包含了更多信息用于演化。
        self._init_state = nn.Parameter(torch.randn(hidden_dims[0]) / math.sqrt(hidden_dims[0]))

        # ==== 构建动力学网络 (Dynamics) ====
        dynamics = []
        
        # 循环构建 ODE 函数。
        # ★ 当前: separate=1，循环只运行 1 次。
        for i in range(separate):
            # 1. dstate_net: 定义连续时间段内的漂移 (Drift)。
            # 即计算 dh(t)/dt = f(t, h(t))。
            # 输入输出维度: hidden_dims[0] // separate = 32 // 1 = 32。
            # 这是一个全连接的微分方程网络。
            dstate_net = construct_diffeqnet(
                input_dim=hidden_dims[0] // separate,   # 32
                hidden_dims=hidden_dims[1:],            # [32]
                output_dim=hidden_dims[0] // separate,  # 32
                time_dependent=False, 
                actfn=actfn,                            # "softplus"
                zero_init=True
            )
            
            # 2. update_net: 定义事件发生瞬间的跳跃 (Jump)。
            # 即计算 h(t+) = Update(h(t-), event_data)。
            # ★ 当前 style="gru"
            if style in ["split", "simple"]:
                update_net = construct_diffeqnet(...) 
            elif style in ["gru"]:
                # 使用 GRUCell 作为更新机制。这里nn.GRUCell是初始化了一个类，指定了input_size和hidden_size.
                # 后续使用时候, 要进一步输入x_t（当前特征）和h_x（上一步的隐藏状态）
                # 输入维度: cond_dim (2, 即经纬度)
                # 隐藏层维度: 32 (状态向量大小)
                update_net = nn.GRUCell(input_size=cond_dim, hidden_size=hidden_dims[0] // separate)
                
            # 将定义好的“漂移网络”和“跳跃网络”打包进对应的 ODEFunc 类中。
            # ★ 当前: 使用 GRUHiddenStateODEFunc
            dynamics.append(self.dynamics_dict[style](dstate_net, update_net))

        # 将列表封装为 ModuleList，支持多流处理（虽然当前只有 1 个流）。
        self.hidden_state_dynamics = HiddenStateODEFuncList(*dynamics)

        # ==== 构建强度函数网络 (Intensity Net) ====
        # 将隐藏状态映射到最终的标量强度值 λ(t)。
        # 输入维度: self.hdim (16) 
        # 注意：状态向量全是 32 维，但这里只取前 16 维计算强度。
        # 输出: 1 (标量)
        intensity_net = nn.Sequential(
            nn.Linear(self.hdim, self.hdim * 4), # 16 -> 64
            nn.Softplus(),
            nn.Linear(self.hdim * 4, 1),         # 64 -> 1
        )
        
        # 封装强度计算逻辑
        intensity_odefunc = IntensityODEFunc(self.hdim, self.hidden_state_dynamics, intensity_net)
        
        # ==== 初始化 ODE 求解器 ====
        # 使用自定义的 TimeVariableODE 求解器。
        # 传入 tol (1e-4) 和 otreg_strength (1e-4)。
        self.ode_solver = TimeVariableODE(intensity_odefunc, atol=tol, rtol=tol, energy_regularization=otreg_strength)

    def logprob(self, event_times, spatial_locations, input_mask, t0, t1):
        intensities, Lambda, _ = self.integrate_lambda(event_times, spatial_locations, input_mask, t0, t1)
        log_intensities = torch.log(intensities + 1e-8)
        log_intensities = torch.where(input_mask.bool(), log_intensities, torch.zeros_like(log_intensities))
        logprob = torch.sum(log_intensities, dim=1) - Lambda
        return logprob

    def get_intensity(self, state):
        return self.ode_solver.func.get_intensity(state)

    def integrate_lambda(self, event_times, spatial_location, input_mask, t0, t1, nlinspace=1):
        """
        Args:
            event_times: (N, T)
            spatial_location: (N, T, D)
            input_mask: (N, T)
            t0: (N,) or (1,)
            t1: (N,) or (1,)
        """

        """
        [核心逻辑导读]
        本函数实现了神经点过程 (Neural Point Process) 的核心循环：分段计算对数似然。
        
        对于序列中的每一个事件区间 (t_{i-1} -> t_i)，模型依次执行以下三个关键步骤：
        
        1. 【连续演化】 -> self.ode_solver.integrate
           - 动作：求解 ODE，将隐藏状态 h(t) 从上一个时刻推进到当前时刻。以及计算强度积分，用于loss。
           - 目的：计算该时间段内的"累积强度" (Compensator, Λ)，用于衡量"未发生事件"的概率(生存项)。
           
        2. 【瞬时评估 (Emit)】 -> self.get_intensity
           - 动作：在时间到达 t_i 瞬间，基于当前状态计算瞬时强度 λ(t_i)，用于loss.
           - 目的：计算"发生当前事件"的概率密度(事件项)，这是我们需要最大化的目标的一部分。
           
        3. 【离散跳跃 (Jump)】 -> self.hidden_state_dynamics.update_state
           - 动作：使用 GRU 单元，融合当前发生的真实事件信息 (时间、地点)。
           - 目的：突变隐藏状态 (h_new = GRU(h_old, event))，为下一段演化调整方向。
           
        注：循环结束后，还会额外计算最后一次事件到观测窗口结束 (t_N -> t_end) 的残余积分。
        """

        N, T = event_times.shape

        if not self.cond:
            # disable dependence on spatial sample.
            spatial_location = None

        if input_mask is None:
            input_mask = torch.ones_like(event_times)

        input_mask = input_mask.bool()

        # self._init_state = nn.Parameter(torch.randn(hidden_dims[0]) / math.sqrt(hidden_dims[0]))
        # tensor[None] 完全等价于 tensor.unsqueeze(0)
        init_state = self._init_state[None].expand(N, -1)
        state = (
            torch.zeros(N).to(init_state),  # Lambda(t_0)
            init_state,
        )

        # t0代表积分的起点。这时候可以认为没有任何事件发生
        t0 = t0 if torch.is_tensor(t0) else torch.tensor(t0)
        t0 = t0.expand(N).to(event_times)

        self.ode_solver.nfe = 0
        intensities = []
        prejump_hidden_states = []
        for i in range(T):
            # i=0时,相当于发生了第一次观测。对应第0个index,叫做t1_0。
            # T表示第T次事件观测
            # Set t1 = t0 if the input is masked out at time t1.
            t1_i = torch.where(input_mask[:, i], event_times[:, i], t0)
            
            # 输入
            ## state=(Lambda, h), Lambda代表累积强度, 形状: (N,) (N = batch_size)
            ## h代表隐藏状态, 形状: (N,D) (D = 隐藏层维度hidden_dims)
            
            # 输出
            ## ODE 解算器的输出，包含了从 t0 到 t1 积分路径上的所有采样点状态。
            ## 数据结构: 元组 Tuple(Tensor, Tensor) -> (Lambda_traj, h_traj)
            # -----------------------------------------------------------------------------------------
            # 1. Lambda_traj (累积强度轨迹)
            #    - 形状: (L, N)
            #    - 维度说明:
            #        * L (nlinspace+1): 时间维度。包括起点和终点的时间
            #        * N (Batch Size): 样本维度。代表批次中的 N 个序列。
            #    - 物理含义: 记录了每个时间采样点上的累积强度值 \Lambda(t) = \int_{t0}^{t} \lambda(\tau) d\tau
            #
            # 2. h_traj (隐藏状态轨迹)
            #    - 形状: (L, N, D)
            #    - 维度说明:
            #        * L (nlinspace+1): 时间维度。
            #        * N (Batch Size): 样本维度。
            #        * D (Hidden Dim): 特征维度。即 hidden_dims[0]。
            #    - 物理含义: 记录了每个时间采样点上的神经点过程隐藏状态向量 h(t)。
            # 3. 两者关系
            #    * λ(t)=Softplus(W⋅h(t))
            #    * Λ(t)=∫λ(τ)dτ （t_0到t的积分）
            #    * 在对应时刻的λ(t_i)及累积强度得到的话，loss就可以直接计算了
            state_traj = self.ode_solver.integrate(t0, t1_i, state, nlinspace=nlinspace, method="dopri5" if self.training else "dopri5")
            # i=0, [h(t0),h(t1_0)]
            # i>0, [h(t1_i)]
            hiddens = state_traj[1]  # (1 + nlinspace, N, D)
            if i > 0:
                hiddens = hiddens[1:]
            
            hiddens = torch.where(input_mask[:, i].reshape(1, -1, 1).expand_as(hiddens), hiddens, torch.zeros_like(hiddens))
            # prejump_hidden_states = [ h(t0), h(t1), h(t2), h(t3), ... ]
            prejump_hidden_states.append(hiddens)

            # state_traj=(Lambda_traj, h_traj)
            # -1代表取每个的时间终点值
            state = tuple(s[-1] for s in state_traj)
            Lambda, tpp_state = state
            intensities.append(self.get_intensity(tpp_state).reshape(-1))

            if i < T - 1 or t1 is not None:
                # 1. 提取当前事件的空间坐标
                # spatial_location: (N, T, D_spatial) -> cond: (N, D_spatial)
                cond = spatial_location[:, i] if spatial_location is not None else None
                # 2. 传入 update_state
                # h(t-)->h(t+)
                updated_tpp_state = self.hidden_state_dynamics.update_state(event_times[:, i], 
                                                                            tpp_state, cond=cond)
                tpp_state = torch.where(input_mask[:, i].reshape(-1, 1).expand_as(tpp_state), updated_tpp_state, tpp_state)
                state = (Lambda, tpp_state)

            # Track t0 as the last valid event time.
            t0 = torch.where(input_mask[:, i], event_times[:, i], t0)

        # 求解从最后一个事件时刻到观测结束时刻(t1)的ODE，计算这段空白期的累积强度以完善对数似然函数。
        if t1 is not None:
            t1 = t1 if torch.is_tensor(t1) else torch.tensor(t1)
            t1 = t1.expand(N).to(event_times)
            state_traj = self.ode_solver.integrate(t0, t1, state, nlinspace=nlinspace, method="dopri5" if self.training else "dopri5")

            hiddens = state_traj[1][1:]
            prejump_hidden_states.append(hiddens)

            state = tuple(s[-1] for s in state_traj)

        Lambda, _ = state  # (N,)
        intensities = torch.stack(intensities, dim=1)  # (N, T)
        prejump_hidden_states = torch.cat(prejump_hidden_states, dim=0).transpose(0, 1)  # (N, T * nlinspace, D)
        return intensities, Lambda, prejump_hidden_states


ACTFNS = {
    "softplus": lambda dim: diffeq_layers.diffeq_wrapper(nn.Softplus()),
    "swish": lambda dim: diffeq_layers.diffeq_wrapper(Swish(dim)),
    "celu": lambda dim: diffeq_layers.diffeq_wrapper(nn.CELU()),
    "relu": lambda dim: diffeq_layers.diffeq_wrapper(nn.ReLU(inplace=True))
}


def construct_diffeqnet(input_dim, hidden_dims, output_dim, time_dependent=False, actfn="softplus", zero_init=False, gated=False):

    linear_fn = diffeq_layers.IgnoreLinear if time_dependent else diffeq_layers.ConcatLinear_v2

    if gated:
        linear_fn = GatedLinear

    layers = []
    if len(hidden_dims) > 0:
        dims = [input_dim] + list(hidden_dims)
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers.append(linear_fn(d_in, d_out))
            layers.append(ActNorm(d_out))
            if not gated:
                layers.append(ACTFNS[actfn](d_out))
        layers.append(linear_fn(hidden_dims[-1], output_dim))
    else:
        layers.append(linear_fn(input_dim, output_dim))

    # Initialize to zero.
    if zero_init:
        for m in layers[-1].modules():
            if isinstance(m, nn.Linear):
                m.weight.data.fill_(0)
                if m.bias is not None:
                    m.bias.data.fill_(0)
    diffeqnet = diffeq_layers.SequentialDiffEq(*layers)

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

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.gate = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(x) * torch.sigmoid(self.gate(x))


class TimeVariableODE(nn.Module):
    """
    [类说明]
    这是一个支持“变长时间间隔”的 ODE 求解器封装。
    核心机制：利用数学上的积分换元法，将任意物理时间段 [t0, t1] 映射到固定的虚拟时间段 [0, 1] 上求解。
    同时计算能量正则化项 (Energy Regularization)。
    """

    # 这是一个放在类体中的类属性（Class Attribute），所有实例共享该值；
    # 当通过 self.start_time 访问且实例本身未定义该属性时，Python 会自动查找并使用这个类属性值。
    start_time = 0.0
    end_time = 1.0

    def __init__(self, 
                 func, #(nn.Module) 定义导数的微分方程函数 (即 IntensityODEFunc)。输入 (t, x)，输出 dx/dt。
                 atol=1e-6, #绝对容差，控制求解精度。
                 rtol=1e-6, #相对容差，控制求解精度。
                 method="dopri5", #求解器算法，默认 "dopri5"。
                 energy_regularization=0.01 #(float) 正则化强度，用于平滑轨迹。
                 ):
        super().__init__()
        self.func = func
        self.atol = atol
        self.rtol = rtol
        self.method = method
        self.energy_regularization = energy_regularization
        self.nfe = 0 #函数评估次数(Number of Function Evaluations)。它不参与模型计算，只用来统计“计算量/耗时程度”，是一个用于性能分析的监控指标。

    def integrate(self, t0, t1, x0, nlinspace=1, method=None):
        """
        [函数功能]: 
        这并非标准的odeint调用，而是集成了
        1. “物理时间重参数化”（解决变长对齐）
        2. “能量正则化”（强制轨迹平滑）
        的深度定制求解器。

        这部分不懂, 没法理解。知道输入和输出是什么即可

        [输入参数备注]:
        1. t0 (Tensor): 
           - 含义: 本次积分的物理起始时间。
           - 形状: (Batch_Size,) 或 (1,)
        2. t1 (Tensor): 
           - 含义: 本次积分的物理终止时间。
           - 形状: (Batch_Size,) 或 (1,)
        3. x0 (Tuple): 
           - 含义: 初始时刻的系统状态元组。通常包含 (Lambda, hidden_state)。
           - 形状: ((Batch,), (Batch, Hidden_Dim))
        4. nlinspace (int): 
           - 含义: 输出中间点的数量。默认为1，只输出终点。
        5. method (str, optional): 
           - 含义: 临时指定本次积分使用的算法。

        [返回值]:
            
            这是一个包含两个 Tensor 的元组 (Tuple):
            return (Lambda_traj, h_traj)

            1. Lambda_traj (Tensor): 
            - 含义: 累积强度 Λ(t) 的演化轨迹
            - 形状: (nlinspace + 1, Batch) 
            - 注意: 第一个时间步是初始值，最后一个时间步是 t1 时刻的值。

            2. h_traj (Tensor):
            - 含义: 隐藏状态 h(t) 的演化轨迹
            - 形状: (nlinspace + 1, Batch, Hidden_Dim)

        [特别注意 - 关于返回值的魔法]:
        虽然在函数内部计算了 energy (正则化项)，但最终并没有返回它。
        代码最后一行调用了 WrapRegularization.apply(reg, *xs)。
        WrapRegularization 的 forward 函数只返回 *xs (即上面的 Lambda 和 h)，
        而将 reg 藏在计算图中用于反向传播计算梯度。
        """
        assert nlinspace > 0
        method = method or self.method
                
        solution = odeint(
            self, # 对应微分函数f。self表示自身的，看forward部分
            (t0, t1, torch.zeros(1).to(x0[0]), *x0), # 这是积分的初始值！
                                                     # 包含5部分内容的扁平元组(t0,t1,energy,Lambda, h)
                                                     # 其中*x0是x0的解包。x0=(Lambda, h), 就会变成Lambda, h。这样才形成上述的最终5个部分
            torch.linspace(self.start_time, self.end_time, nlinspace + 1).to(t0), #to(t0)的含义是，将张量移动到和t0相同的设备
            rtol=self.rtol,
            atol=self.atol,
            method=method,
        )
        _, _, energy, *xs = solution
        reg = energy * self.energy_regularization

        # ===================== 这个返回非常复杂，本质上是向后传播的求解 =====================
        # WrapRegularization 是一个自定义算子，内部包含 forward (前向传播) 和 backward (反向传播) 两个函数。
        # 这里使用 .apply(reg, *xs) 启动算子，涉及两次关键的参数对齐：
        # 1. [前向对齐]: 调用 apply(reg, *xs) 时，PyTorch 会自动在第一位插入 ctx (上下文管理器)，
        #    因此用户的输入 (reg, *xs) 会自动对齐到 forward(ctx, reg, *x) 的后两个参数位置。
        # 2. [反向对齐]: 这里的 apply 虽然只返回了 xs (forward的输出)，但在反向传播时，
        #    backward 函数必须返回与 forward 输入参数 (reg, *x) 严格一一对应的梯度 (grad_reg, *grad_x)
        return WrapRegularization.apply(reg, *xs)

    def forward(self, s, state):
        """
        [函数功能]
        计算增广状态关于虚拟时间 s 的导数。
        这是 ODE 求解器在积分循环中反复调用的函数。

        [输入参数]
        1. s (Tensor):
           - 虚拟时间进度。
           - 无论真实的物理时间 t 是多少，s 的范围永远是 [0.0, 1.0]。
        2. state (Tuple):
           - 当前时刻的完整增广状态。
           - 包含: (t0, t1, current_energy, *x)

        [返回值]
        - tuple: 所有状态变量关于 s 的导数 (d_t0, d_t1, d_energy, *dx_ds)。
        """
        self.nfe += 1 #记录被调用的次数，用于性能分析

        # === 1. 解包状态 (Unpacking) ===
        # t0: 物理起始时间 (Batch常量)
        # t1: 物理终止时间 (Batch常量)
        # _: 当前累积的 energy。计算导数时不需要知道当前积累了多少，只需要知道现在的增长率，所以忽略。
        # *x: 实际的模型状态 (Lambda, h)
        t0, t1, _, *x = state

        # === 2. 时间映射 (Time Mapping) ===
        # 核心数学公式: t(s) = t0 + s * (t1 - t0)
        # 这是一个线性插值。s=0时对应t0，s=1时对应t1。

        # 计算物理时间跨度 ratio = t1 - t0
        # (self.end_time - self.start_time) 通常是 1.0 - 0.0 = 1.0
        ratio = (t1 - t0) / (self.end_time - self.start_time)

        # 算出当前的真实物理时间 t
        t = (s - self.start_time) * ratio + t0

        with torch.enable_grad():
            # 开启梯度，因为我们需要计算 energy (dx的平方)，这涉及到梯度的梯度
            x = tuple(x_.requires_grad_(True) for x_ in x)

            # === 3. 计算物理导数 (Physical Derivative) ===
            # 调用 IntensityODEFunc 计算 dx/dt
            # 也就是：在真实世界里，状态每一秒变化多少？
            dx = self.func(t, x)

            # === 4. 链式法则换元 (Chain Rule) ===
            # 关键步骤！求解器是在对 s 积分，所以它需要的是 dx/ds。
            # 根据链式法则: dx/ds = (dx/dt) * (dt/ds)
            # 而 dt/ds = ratio (即 t1 - t0)
            # 物理含义: 如果时间跨度很大(ratio大)，为了在 s=0->1 内跑完，变化的速率必须很快。
            dx = tuple(dx_ * ratio.reshape(-1, *([1] * (dx_.ndim - 1))) for dx_ in dx)

            # === 5. 计算能量导数 (Energy Derivative) ===
            # 定义: 导数的 L2 范数 (平方和)。
            # d_energy/ds = ||dx/ds||^2
            # 物理含义: 这一步“走”得越费劲（变化越剧烈），消耗的能量越多。
            # 除以 numel() 是为了取平均值，消除维度大小的影响。
            d_energy = sum(torch.sum(dx_ * dx_) for dx_ in dx) / sum(x_.numel() for x_ in x)

        if not self.training:
            dx = tuple(dx_.detach() for dx_ in dx)

        return tuple([torch.zeros_like(t0), # d(t0)/ds = 0 (t0是常数，不随s变化)
                      torch.zeros_like(t1), # d(t1)/ds = 0 (t1是常数，不随s变化)
                      d_energy,             # d(energy)/ds (能量积累率)
                      *dx                   # d(x)/ds (Lambda和h的变化率)
                      ])                 

    def extra_repr(self):
        return f"method={self.method}, atol={self.atol}, rtol={self.rtol}, energy={self.energy_regularization}"

# ==== 辅助类：用于反向传播时处理正则化项 ====
class WrapRegularization(torch.autograd.Function):
    """
    [类含义]
    这是一个自定义的微分算子。
    作用：将正则化项 (reg) "旁路注入" 到梯度计算中。
    
    现象：
    - Forward 时：输入 (reg, x)，输出 (x)。(reg 被隐藏了)
    - Backward 时：接收 x 的梯度，输出 (1.0, x的梯度)。(reg 获得了 1.0 的梯度)
    
    结果：
    reg 的值虽然没有输出给下一层，但它的数值大小会通过梯度回传，被优化器努力减小。
    这实现了 "Total Loss = Task Loss + reg" 的效果。
    """
    @staticmethod
    def forward(ctx, reg, *x):
        """
        [前向传播]
        
        [输入自变量]:
        1. ctx (Context对象): 
           - 含义: PyTorch 的上下文管理器。
           - 作用: 用于在 forward 和 backward 之间传递数据（类似存包处）。
        2. reg (Tensor): 
           - 含义: 计算出来的正则化项（如能量消耗 Energy）。
           - 形状: 标量 (Scalar)。
           - 目的: 我们希望优化器能最小化这个值。
        3. *x (Tuple of Tensors): 
           - 含义: 实际的模型状态（如 Lambda, h）。
           - 作用: 这是后续网络真正需要的数据。

        [返回值]:
           - x (Tuple): 原样返回模型状态，丢弃了 reg。
             这样外部代码（如 Loss 计算函数）就不需要处理多余的 reg 参数了。
        """
        # 把 reg 存起来，因为反向传播时需要知道它的形状/设备信息来生成全是 1 的梯度
        ctx.save_for_backward(reg)
        return x

    @staticmethod
    def backward(ctx, *grad_x):
        """
        [反向传播]
        
        [输入自变量]:
        1. ctx (Context对象): 
           - 含义: 刚才在 forward 里存东西的地方。
        2. *grad_x (Tuple of Tensors): 
           - 含义: 从 Loss 函数传回来的、关于输出 x 的梯度。
           - 数学含义: d(Final_Loss) / d(x)

        [返回值]:
           必须返回与 forward 输入参数一一对应的梯度：(对reg的梯度, 对x的梯度...)
           
           - 第 1 项: torch.ones_like(reg)
             - 含义: 赋予 reg 的梯度为 1.0。
             - 原理: 根据链式法则，如果 L_total = L_task + 1.0 * reg，
                     那么 d(L_total)/d(reg) = 1.0。
             - 效果: 告诉前面的层，"reg 越大 Loss 越大"，所以优化器会把 reg 变小。
             
           - 第 2 项: *grad_x
             - 含义: 原封不动地把 x 的梯度传回去。
             - 效果: 不影响模型主任务的学习。
        """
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
