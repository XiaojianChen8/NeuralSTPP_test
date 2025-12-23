# Copyright (c) Facebook, Inc. and its affiliates.

import torch
import torch.nn as nn

from .wrappers import diffeq_wrapper

# SequentialDiffEq来自diffeq_layers.containers
# 简单总结就是：1.改变了接口为(x,t)而不是x。2. 整合成一个端对端输出网络，而不是layers那样的list

# SequentialDiffEq 是一个用于构建微分神经网络的模块容器，专门用于神经微分方程（Neural ODE）建模。
# 与标准 nn.Sequential 不同，SequentialDiffEq 明确要求每一层的 forward 接口为：
#     layer(t, x)
# 即每一层都必须接受时间变量 t，即使该层实际内部不使用 t。
# 这是为了兼容 ODE 求解器（如 odeint），因为 ODE 的动力学函数必须定义为 f(t, x) 的形式。
# 内部通过 diffeq_wrapper 包装每一层，以确保符合 f(t, x) 接口规范。
# diffeq_wrapper会根据本身layer是否含有t进行对应修改，如果time_dependent=False的，增加接口t；如果True，则不改变。
class SequentialDiffEq(nn.Module):
    """A container for a sequential chain of layers. Supports both regular and diffeq layers.
    """

    def __init__(self, *layers):
        super(SequentialDiffEq, self).__init__()
        self.layers = nn.ModuleList([diffeq_wrapper(layer) for layer in layers])

    def forward(self, t, x):
        for layer in self.layers:
            x = layer(t, x)
        return x


class MixtureODELayer(nn.Module):
    """Produces a mixture of experts where output = sigma(t) * f(t, x).
    Time-dependent weights sigma(t) help learn to blend the experts without resorting to a highly stiff f.
    Supports both regular and diffeq experts.
    """

    def __init__(self, experts):
        super(MixtureODELayer, self).__init__()
        assert len(experts) > 1
        wrapped_experts = [diffeq_wrapper(ex) for ex in experts]
        self.experts = nn.ModuleList(wrapped_experts)
        self.mixture_weights = nn.Linear(1, len(self.experts))

    def forward(self, t, y):
        dys = []
        for f in self.experts:
            dys.append(f(t, y))
        dys = torch.stack(dys, 0)
        weights = self.mixture_weights(t).view(-1, *([1] * (dys.ndimension() - 1)))

        dy = torch.sum(dys * weights, dim=0, keepdim=False)
        return dy
