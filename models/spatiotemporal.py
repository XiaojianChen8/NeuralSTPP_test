# Copyright (c) Facebook, Inc. and its affiliates.

from abc import ABCMeta, abstractmethod
import torch
import torch.nn as nn
from models.spatial import JumpCNF, SelfAttentiveCNF, ConditionalGMM
from models.temporal import NeuralPointProcess


# SpatiotemporalModel 是一个抽象类（Abstract Base Class），继承自 nn.Module，
# 并通过 metaclass=ABCMeta 声明为抽象基类 —— 这是 Python 中定义抽象类的标准写法。
#
# 注意：@abstractmethod 必须配合 metaclass=ABCMeta 才能生效。
# 如果只写 @abstractmethod 而不写 metaclass=ABCMeta，那么这个类仍然是普通类，
# Python 不会强制检查子类是否实现抽象方法，容易埋下运行时错误。
#
# 抽象类不能被直接实例化（即不能 new 一个出来），只用于定义接口规范（这要metaclass=ABCMeta和@abstractmethod配合）。
#
# 所有继承该抽象类的子类（例如 JumpCNFSpatiotemporalModel）**必须实现**下列两个抽象方法：
#   1. forward(self, event_times, spatial_locations, input_mask, t0, t1)
#   2. spatial_conditional_logprob_fn(self, t, event_times, spatial_locations, t0, t1)
#
# 且函数名和输入参数个数必须一致（或兼容），这是接口的一部分；
# 若不实现，将在实例化时报错（TypeError: Can't instantiate abstract class ...）。
#
# 抽象方法设计的目的是统一接口：使不同时空模型都能被训练器或生成器模块一致地调用。
#
# ✅ 示例：如果 forward 写成 forward(event_times)，或者换了函数名，就不满足接口规范。
class SpatiotemporalModel(nn.Module, metaclass=ABCMeta):
    @abstractmethod
    def forward(self, event_times, spatial_locations, input_mask, t0, t1):
        """
        Args:
            event_times: (N, T)            # 每个样本的事件时间序列
            spatial_locations: (N, T, D)   # 每个样本的空间位置序列
            input_mask: (N, T)             # 有效事件掩码（用于处理变长轨迹）
            t0: () or (N,)                 # 时间区间开始点
            t1: () or (N,)                 # 时间区间结束点
        """
        pass
    @abstractmethod
    def spatial_conditional_logprob_fn(self, t, event_times, spatial_locations, t0, t1):
        """
        给定历史轨迹，在指定时间 t 进行空间分布建模，输出 log-probability。
        常用于采样或可视化空间条件分布。
        """
        pass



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


##################### 这是最重要的主函数框架 ########################

# SharedHiddenStateSpatiotemporalModel 是一个抽象基类（通过 metaclass=ABCMeta 声明），
# 用于定义共享隐藏状态的时空联合建模结构。它继承自 SpatiotemporalModel，并在内部实现了大部分通用功能。
#
# 核心特点如下：
# - 包含一个抽象方法 _build_spatial_model，所有子类必须实现该函数（并接口对齐），否则无法实例化；
# - _build_spatial_model 用于构造具体的空间模型（如 JumpCNF），可根据传入参数灵活定义结构；
# - 其余关键函数如 forward、sample_spatial 等已经在该类中统一实现，子类可直接继承使用；
# - 这种设计方式避免了子类重复造轮子，保持了结构规范与代码复用性；
#
# 例如：JumpCNFSpatiotemporalModel 是该类的一个子类，仅通过实现 _build_spatial_model 
class SharedHiddenStateSpatiotemporalModel(SpatiotemporalModel, metaclass=ABCMeta):
    def __init__(
                self, 
                dim=2, 
                hidden_dims=[64, 64, 64], 
                tpp_hidden_dims=[8, 20], 
                tpp_cond=False, 
                tpp_style="split",
                actfn="softplus", 
                tpp_actfn="softplus", 
                zero_init=True, 
                share_hidden=False, 
                solve_reverse=False, 
                tpp_otreg_strength=0.0, 
                tol=1e-6, 
                **kwargs):
        super().__init__()
        tpp_hidden_dims = [h for h in tpp_hidden_dims]

        #对temporal_model进行赋值
        self.temporal_model = NeuralPointProcess(
            cond_dim=dim, hidden_dims=tpp_hidden_dims, cond=tpp_cond, style=tpp_style, actfn=tpp_actfn, hdim=tpp_hidden_dims[0] // 2,
            separate=2 if not share_hidden else 1, tol=tol, otreg_strength=tpp_otreg_strength)
        


        # 自动执行 _build_spatial_model 函数
        # self.spatial_model 在子类的 _build_spatial_model() 中初始化，负责建模空间条件分布
        # 在整个类中没有显式出现 .spatial_model 属性的赋值，这是因为它通过 _build_spatial_model 间接完成初始化。
        # 当前模型为 JumpCNFSpatiotemporalModel(SharedHiddenStateSpatiotemporalModel)，
        # 其 _build_spatial_model 实际调用的是 models.spatial.JumpCNF。

        # ---------------------------------------------------------------------------
        # 构建空间建模模块 JumpCNF（用于建模 dx/dt），对应论文中的公式 (16)-(18)
        # ---------------------------------------------------------------------------
        self._build_spatial_model(
            dim,                          # 输入空间维度（如 x 为二维坐标）
            hidden_dims,                  # JumpCNF 中 ODE 模块的隐藏层结构（如 [64, 64, 64]）
            actfn,                        # 激活函数类型，常用 "softplus"
            zero_init,                    # 是否对最后一层使用零初始化，便于 CNF 的稳定训练

            aux_dim=tpp_hidden_dims[0] // 2,
                                           # 空间建模中使用的隐藏状态维度 h(t) 的一部分（如 128 → 64）
                                           # 对应公式 f(t, x, h) 中的 h，这里仅使用前一半维度
                                           # 是一种工程近似策略，能降低计算量，可能牺牲部分表达能力

            aux_odefunc=self.temporal_model.hidden_state_dynamics if solve_reverse else zero_diffeq,
                                           # 空间建模中对 h(t) 的微分函数，用于模拟 dh/dt
                                           # 若 solve_reverse=True，则空间建模与 temporal 模块共享动力学函数（联合建模 x 和 h）
                                           # 否则设为 zero_diffeq，表示空间部分不更新 h（仅作为条件）

            tol=tol,                       # ODE 解算的精度容差（传递给 torchdiffeq 解算器）
            **kwargs                       # 其他配置参数，如 flow 层数、正则化等
        )
        # 共享隐藏状态机制说明：
        # 时间模型和空间模型都依赖同一个隐藏状态向量 h(t)，但使用方式不同：
        # - 时间部分是 h(t) 的“主控方”，显式建模并驱动其演化（如通过 RNN/ODE 更新 dh/dt）
        # - 空间部分是 h(t) 的“读取方”，可选择是否联合建模（使用 AuxODEFunc），但通常仅使用部分维度
        # 这种设计体现了 SharedHiddenStateSpatiotemporalModel 的解耦思想 —— 一套状态 h(t)，两类用途。



    @abstractmethod
    def _build_spatial_model(self, dim, hidden_dims, actfn, zero_init, aux_dim, aux_odefunc, **kwargs):
        pass

    ############################# 求temporal和spatial的loss的核心部分
    def forward(self, event_times, spatial_locations, input_mask, t0, t1):
        # 模型主前向传播函数，用于计算时空联合对数似然：
        # 1. temporal_model 计算时间点过程的强度函数 λ(t)、积分项 Λ 及隐藏状态序列；
        # 2. 空间模型使用这些隐藏状态计算空间 log-likelihood；
        # 输出为空间和时间两部分 log-likelihood（每条轨迹一值）
        
        ########## 时间部分
        intensities, Lambda, hidden_states = self.temporal_model.integrate_lambda(event_times, spatial_locations, input_mask, t0, t1)
        time_loglik = torch.sum(torch.log(intensities + 1e-8) * input_mask, dim=1) - Lambda
        hidden_states = hidden_states[:, 1:-1]  # 去除首尾隐藏状态（分别对应 t0 和 t1）
        ##########
        
        ########## 空间部分
        space_loglik = self.spatial_model.logprob(event_times, spatial_locations, input_mask, aux_state=hidden_states)
        return space_loglik, time_loglik


    def spatial_conditional_logprob_fn(self, t, event_times, spatial_locations, t0, t1):
        """
        构造在时间 t 时刻的空间条件对数概率函数 log p(x | t, history)，用于评估/采样。

        ✅ 本函数是 SharedHiddenStateSpatiotemporalModel 的高层接口：
        - 它调用 temporal 模型 temporal_model.integrate_lambda(...) 获取 h(t)
        - 然后调用空间模型 spatial_model.spatial_conditional_logprob_fn(...) 计算 log-prob

        🧠 总结调用关系如下：
        SharedHiddenStateSpatiotemporalModel.spatial_conditional_logprob_fn(...)
            → temporal_model.integrate_lambda(...)  # 提取隐藏状态 h(t)
            → spatial_model.spatial_conditional_logprob_fn(...)  # 使用 h(t) 评估空间 log p(x | t, h)

        📌 注意：
        - h(t) 是隐变量，由 temporal 模型决定，在此函数中对给定时刻 t 求出
        - 空间模型本身不会生成 h(t)，而是依赖外部传入（解耦机制）
        - 返回的是在当前时间 t 上，结合历史轨迹，得到的空间概率 log p(x)

        Args:
            t: 当前评估时间点（标量）
            event_times: 历史事件时间序列 (T,)
            spatial_locations: 历史空间轨迹序列 (T, D)
            t0: temporal 模型积分起点
            t1: temporal 模型积分终点（此处未用）

        Returns:
            log p(x | t, history)：空间条件对数概率函数，表示在当前时间点 t 给定历史后，某位置 x 的概率密度
        """

        # 拼接当前时刻 t 到历史时间序列末尾（构造完整轨迹 [t₀, ..., t])
        hidden_state_times = torch.cat([
            event_times, 
            torch.tensor(t).reshape(-1).to(event_times)
        ]).reshape(1, -1)  # shape: (1, T+1)

        # 获取隐藏状态序列，提取当前 t 对应的 h(t)
        _, _, hidden_states = self.temporal_model.integrate_lambda(
            hidden_state_times,
            spatial_locations[None],  # 扩展为 batch size = 1
            input_mask=None,
            t0=t0,
            t1=None
        )

        # 去除 t0 的隐藏状态，仅保留 t 对应的 h(t)
        hidden_states = hidden_states[:, 1:]  # shape: (1, D_h)

        # 将 h(t) 传入空间模型，计算 log p(x | t, h(t))
        return self.spatial_model.spatial_conditional_logprob_fn(
            t,
            event_times,
            spatial_locations,
            aux_state=hidden_states
        )


    def vector_field_fn(self, t, event_times, spatial_locations, t0, t1):
        """
        构造在时间 t 时刻的空间向量场函数 f(t, x, h(t))，用于可视化/积分 CNF。
        
        本函数是 SharedHiddenStateSpatiotemporalModel 的高层接口，主要职责是：
        ✅ 调用 temporal_model.integrate_lambda() 得到隐藏状态序列 h(t)
        ✅ 取出指定时间点 t 的隐藏状态 h(t)
        ✅ 将其传入空间模型 self.spatial_model.vector_field_fn()，返回最终的向量场函数

        🧠 总结调用关系如下：
        SharedHiddenStateSpatiotemporalModel.vector_field_fn(...)
            → temporal_model.integrate_lambda(...)  # 得到 h(t)
            → spatial_model.vector_field_fn(...)    # 构造 f(t, x, h(t))

        📌 注意：
        - 空间模型（如 JumpCNF）不会主动生成 h(t)，而是依赖外部传入（解耦设计）
        - h(t) 是一个隐变量，由 temporal 模型提供，是时空建模的“共享状态”
        - 返回的是一个函数 vector_field(x)，可用于输入任意 x 位置，输出对应的 dx/dt

        Args:
            t: 标量时间点，表示当前需要可视化或求导的时刻
            event_times: 历史事件时间序列，形状为 (T,)
            spatial_locations: 对应的空间位置序列，形状为 (T, D)
            t0: 起始时间（用于 temporal 模型）
            t1: 终止时间（未在此函数中使用）

        Returns:
            一个 vector field 函数 vecfield_fn(x)，用于输入 (N, D) 空间点 x，返回 dx/dt 向量
        """

        # 拼接当前时刻 t 到历史时间序列末尾（构造 t₀ ~ tₖ ~ t 的联合轨迹）
        hidden_state_times = torch.cat([
            event_times, 
            torch.tensor(t).reshape(-1).to(event_times)
        ]).reshape(1, -1)  # shape: (1, T+1)

        # 输入轨迹调用 temporal model，计算 t 对应的隐藏状态 h(t)
        _, _, hidden_states = self.temporal_model.integrate_lambda(
            hidden_state_times,                  # 带当前时间 t 的时间序列
            spatial_locations[None],             # 扩展为 batch size = 1
            input_mask=None,
            t0=t0,
            t1=None
        )

        # 去除第一个隐藏状态（对应 t₀），只保留当前 t 对应的 h(t)
        hidden_states = hidden_states[0, 1:]  # shape: (1, D_h)

        # 将 h(t) 交给 spatial_model 的向量场构造器，返回 f(x,t,h(t))
        return self.spatial_model.vector_field_fn(
            t,
            event_times,
            spatial_locations,
            aux_state=hidden_states
        )


    def sample_spatial(self, nsamples, event_times, spatial_locations, input_mask, t0, t1):
        # 给定历史轨迹，在空间模型中进行采样，生成 nsamples 个下一空间点的样本
        # 本质是通过 temporal 模型获得隐藏状态后，调用 CNF 模型的 sample 函数
        intensities, Lambda, hidden_states = self.temporal_model.integrate_lambda(event_times, spatial_locations, input_mask, t0, t1)
        hidden_states = hidden_states[:, 1:-1]  # 去除 t0 和 t1 对应的隐藏状态
        samples = self.spatial_model.sample_spatial(nsamples, event_times, spatial_locations, input_mask, aux_state=hidden_states)
        return samples

########################################################################### 

class JumpCNFSpatiotemporalModel(SharedHiddenStateSpatiotemporalModel):

    def _build_spatial_model(self, dim, hidden_dims, actfn, zero_init, aux_dim, aux_odefunc, **kwargs):
        self.spatial_model = JumpCNF(
            dim=dim, 
            hidden_dims=hidden_dims, 
            actfn=actfn, 
            zero_init=zero_init, 
            aux_dim=aux_dim, 
            aux_odefunc=aux_odefunc, **kwargs,
        )


class SelfAttentiveCNFSpatiotemporalModel(SharedHiddenStateSpatiotemporalModel):

    def _build_spatial_model(self, dim, hidden_dims, actfn, zero_init, aux_dim, aux_odefunc, **kwargs):
        self.spatial_model = SelfAttentiveCNF(dim=dim, hidden_dims=hidden_dims, actfn=actfn, zero_init=zero_init, aux_dim=aux_dim, **kwargs)


class JumpGMMSpatiotemporalModel(SharedHiddenStateSpatiotemporalModel):

    def _build_spatial_model(self, dim, hidden_dims, actfn, zero_init, aux_dim, aux_odefunc, n_mixtures=5, **kwargs):
        self.spatial_model = ConditionalGMM(dim=dim, hidden_dims=hidden_dims, actfn=actfn, aux_dim=aux_dim, n_mixtures=n_mixtures)


def zero_diffeq(t, h):
    return torch.zeros_like(h)
