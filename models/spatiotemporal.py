# Copyright (c) Facebook, Inc. and its affiliates.

from abc import ABCMeta, abstractmethod
import torch
import torch.nn as nn
from models.spatial import JumpCNF, SelfAttentiveCNF, ConditionalGMM
from models.temporal import NeuralPointProcess

class SpatiotemporalModel(nn.Module, metaclass=ABCMeta):
    # 继承 nn.Module：使该类成为一个 PyTorch 模型，拥有可训练参数、支持梯度和 GPU 运算。
    # metaclass=ABCMeta：将该类定义为**抽象基类 (ABC)**。这意味着该类不能直接实例化。
    # 强制要求：任何继承自此类的非抽象子类，必须实现所有用 @abstractmethod 装饰的方法。

    
    """
    该类的核心作用是:
    时空点过程模型的抽象基类。
    定义了模型必须实现的两个核心接口，分别对应“训练”和“应用”两个生命周期。
    """

    @abstractmethod
    def forward(self, event_times, spatial_locations, input_mask, t0, t1):
        """
        [核心作用]: 训练阶段接口 (Training Phase)
        
        描述:
            计算模型在“真实观测数据”上的联合对数似然 (Joint Log-Likelihood)。
            即计算 log P(Time, Space | History)。
            
        功能:
            这是 PyTorch 优化的入口。它必须同时计算：
            1. 时间维度的强度对数和积分项 (Time Loglik)。
            2. 空间维度的概率密度对数 (Space Loglik)。
            两者相加取负即为训练 Loss。
            这部分对应核心代码行:
            space_loglik, time_loglik = model(event_times, spatial_locations, input_mask, t0, t1)

        Args:
            event_times: (N, T) 真实的事件发生时间。
            spatial_locations: (N, T, D) 真实的事件发生位置。
        """
        pass # 抽象方法不需要实现体。

    @abstractmethod
    def spatial_conditional_logprob_fn(self, t, event_times, spatial_locations, t0, t1):
        """
        [核心作用]: 推断与评估阶段接口 (Inference & Evaluation Phase)
        
        描述:
            计算在给定历史事件的情况下，任意指定的“虚拟查询点 (t, x)”处的空间条件概率密度。
            即计算 p(x | t, History)。

        功能:
            该函数不用于计算 Loss，而是用于：
            1. 可视化：在地图网格上逐点计算概率，绘制空间强度热力图 (Heatmap)。
            2. 预测：评估模型认为在未来某时刻 t，事件最可能出现在哪里。
            3. 验证：在测试集的特定网格点上评估模型的泛化能力。
            
        Args:
            t: (float) 想要查询的时间点 (Future/Query Time)。
            spatial_locations: (K, D) 想要查询的空间坐标网格 (Query Locations)。
            event_times, ...: 用于构建历史隐藏状态 h(t) 的上下文数据。
        """
        pass # 抽象方法不需要实现体。


class CombinedSpatiotemporalModel(SpatiotemporalModel):

    def __init__(self, spatial_model, temporal_model):
        super().__init__()
        self.spatial_model = spatial_model
        self.temporal_model = temporal_model

    def forward(self, event_times, spatial_locations, input_mask, t0, t1):
        space_loglik = self._spatial_logprob(event_times, spatial_locations, input_mask)
        time_loglik = self._temporal_logprob(event_times, spatial_locations, input_mask, t0, t1)
        return space_loglik, time_loglik

    def spatial_conditional_logprob_fn(self, t, event_times, spatial_locations, t0, t1):
        return self.spatial_model.spatial_conditional_logprob_fn(t, event_times, spatial_locations)

    def _spatial_logprob(self, event_times, spatial_locations, input_mask):
        return self.spatial_model.logprob(event_times, spatial_locations, input_mask)

    def _temporal_logprob(self, event_times, spatial_locations, input_mask, t0, t1):
        return self.temporal_model.logprob(event_times, spatial_locations, input_mask, t0, t1)


class SharedHiddenStateSpatiotemporalModel(SpatiotemporalModel, metaclass=ABCMeta):

    def __init__(self, 
                    dim=2,                         # 空间数据的维度。例如：2 表示经纬度 (x, y)。
                    hidden_dims=[64, 64, 64],      # 空间模型 (Spatial CNF) 的隐藏层结构。表示 CNF 内部 MLP 的层数和每层神经元数量。
                    tpp_hidden_dims=[8, 20],       # 时间模型 (Temporal TPP) 的隐藏层结构。
                                                   # 注意：tpp_hidden_dims[0] 通常被用作隐藏状态 h_t 的总维度。
                    tpp_cond=False,                # 时间模型是否条件化 (Conditioned)。
                                                   # 如果为 True，时间强度函数 λ(t) 的演化会显式地依赖于空间位置信息。
                    tpp_style="split",             # 时间模型的建模风格。
                                                   # 例如 "gru" 表示使用 GRU 单元更新隐藏状态；"split" 可能指参数化方式的不同。
                    actfn="softplus",              # 空间模型 (CNF) 使用的激活函数。例如 "swish" 或 "softplus"。
                    tpp_actfn="softplus",          # 时间模型 (TPP) 使用的激活函数。通常使用 softplus 以确保强度 λ(t) > 0。
                    zero_init=True,                # 是否零初始化空间流模型。
                                                   # 若为 True，CNF 初始输出接近恒等映射 (Identity)，这通常有助于深层流模型的训练稳定性。
                    share_hidden=False,            # 是否在时间和空间模型之间完全共享隐藏状态。
                                                   # False (默认): 时间模型使用 separate=2，意味着它可能维护两个分离的状态部分或不完全共享。
                                                   # True: 时间模型使用 separate=1，意味着时间和空间模型使用同一个紧密耦合的隐藏状态向量 h_t。
                    solve_reverse=False,           # 是否使用反向时间积分 (Adjoint Method) 来计算梯度。
                                                   # True: 节省显存 (O(1) 内存成本)，但计算较慢且数值上可能不稳定。
                                                   # False: 使用标准反向传播，速度快但显存消耗随时间步数线性增加。
                    tpp_otreg_strength=0.0,        # 时间模型的最优传输 (OT) 正则化强度。
                                                   # 用于惩罚隐藏状态轨迹的传输成本，使轨迹更平滑，提高训练稳定性。
                    tol=1e-6,                      # ODE 求解器 (dopri5 等) 的相对和绝对容差。
                                                   # 值越小，积分越精确，但计算速度越慢。
                    **kwargs                       # 其他传递给 _build_spatial_model 的关键字参数。
                                                   # 例如：layer_type ("concat"), otreg_strength (空间正则化) 等。
                    ):
        super().__init__()
        tpp_hidden_dims = [h for h in tpp_hidden_dims]
        # 构建时间模型: 直接实例化 NeuralPointProcess
        self.temporal_model = NeuralPointProcess(
            cond_dim=dim, hidden_dims=tpp_hidden_dims, cond=tpp_cond, style=tpp_style, actfn=tpp_actfn, hdim=tpp_hidden_dims[0] // 2,
            separate=2 if not share_hidden else 1, tol=tol, otreg_strength=tpp_otreg_strength)
        # 强制要求继承它的子类（如 JumpCNFSpatiotemporalModel）必须明确指定用什么网络来建模空间分布。
        # 只有实现了这个函数，模型才完整。
        self._build_spatial_model(dim, hidden_dims, actfn, zero_init, aux_dim=tpp_hidden_dims[0] // 2,
                                  aux_odefunc=self.temporal_model.hidden_state_dynamics if solve_reverse else zero_diffeq,
                                  tol=tol, **kwargs)

    @abstractmethod
    def _build_spatial_model(self, dim, hidden_dims, actfn, zero_init, aux_dim, aux_odefunc, **kwargs):
        pass

    # 对应其父类SpatiotemporalModel中的核心函数，训练阶段计算space和time的loss
    def forward(self, event_times, spatial_locations, input_mask, t0, t1):
        # 1. 先运行时间模型，得到 hidden_states (h_t)和时间部分似然函数需要的信息
        intensities, Lambda, hidden_states = self.temporal_model.integrate_lambda(event_times, spatial_locations, input_mask, t0, t1)
        # 2. 计算时间部分的似然
        time_loglik = torch.sum(torch.log(intensities + 1e-8) * input_mask, dim=1) - Lambda
        # 3. 处理 hidden_states (去掉首尾，只保留事件发生时刻的状态)
        hidden_states = hidden_states[:, 1:-1]  # Remove first (t=t0) and last (t=t1) hidden states.
        # 4. 调用空间模型计算对数似然，并将时间模型产生的 hidden_states 作为 aux_state 传入
        space_loglik = self.spatial_model.logprob(event_times, spatial_locations, input_mask, aux_state=hidden_states)
        return space_loglik, time_loglik
    # 对应其父类SpatiotemporalModel中的核心函数，推理阶段计算 p(x | t, History)
    def spatial_conditional_logprob_fn(self, t, event_times, spatial_locations, t0, t1):
        hidden_state_times = torch.cat([event_times, torch.tensor(t).reshape(-1).to(event_times)]).reshape(1, -1)
        _, _, hidden_states = self.temporal_model.integrate_lambda(hidden_state_times, spatial_locations[None], input_mask=None, t0=t0, t1=None)
        hidden_states = hidden_states[:, 1:]  # Remove first (t=t0) hidden state.
        return self.spatial_model.spatial_conditional_logprob_fn(t, event_times, spatial_locations, aux_state=hidden_states)
    
    # 相比于上述两个父类中的核心函数，下面两个函数是附带其他作用
    # 可视化：计算空间变换的流场（仅 CNF 有效），可视化连续流 (CNF) 的动力学特征。
    def vector_field_fn(self, t, event_times, spatial_locations, t0, t1):
        hidden_state_times = torch.cat([event_times, torch.tensor(t).reshape(-1).to(event_times)]).reshape(1, -1)
        _, _, hidden_states = self.temporal_model.integrate_lambda(hidden_state_times, spatial_locations[None], input_mask=None, t0=t0, t1=None)
        hidden_states = hidden_states[0, 1:]  # Remove first (t=t0) hidden state.
        return self.spatial_model.vector_field_fn(t, event_times, spatial_locations, aux_state=hidden_states)
    
    # 实现基于历史的空间位置预测生成。
    def sample_spatial(self, nsamples, event_times, spatial_locations, input_mask, t0, t1):
        intensities, Lambda, hidden_states = self.temporal_model.integrate_lambda(event_times, spatial_locations, input_mask, t0, t1)
        hidden_states = hidden_states[:, 1:-1]  # Remove first (t=t0) and last (t=t1) hidden states.
        samples = self.spatial_model.sample_spatial(nsamples, event_times, spatial_locations, input_mask, aux_state=hidden_states)
        return samples


class JumpCNFSpatiotemporalModel(SharedHiddenStateSpatiotemporalModel):
    
    def _build_spatial_model(self, dim, hidden_dims, actfn, zero_init, aux_dim, aux_odefunc, **kwargs):
        self.spatial_model = JumpCNF(
            dim=dim, hidden_dims=hidden_dims, actfn=actfn, zero_init=zero_init, aux_dim=aux_dim, aux_odefunc=aux_odefunc, **kwargs,
        )


class SelfAttentiveCNFSpatiotemporalModel(SharedHiddenStateSpatiotemporalModel):

    def _build_spatial_model(self, dim, hidden_dims, actfn, zero_init, aux_dim, aux_odefunc, **kwargs):
        self.spatial_model = SelfAttentiveCNF(dim=dim, hidden_dims=hidden_dims, actfn=actfn, zero_init=zero_init, aux_dim=aux_dim, **kwargs)


class JumpGMMSpatiotemporalModel(SharedHiddenStateSpatiotemporalModel):

    def _build_spatial_model(self, dim, hidden_dims, actfn, zero_init, aux_dim, aux_odefunc, n_mixtures=5, **kwargs):
        self.spatial_model = ConditionalGMM(dim=dim, hidden_dims=hidden_dims, actfn=actfn, aux_dim=aux_dim, n_mixtures=n_mixtures)


def zero_diffeq(t, h):
    return torch.zeros_like(h)
