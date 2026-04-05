# moe.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import ChebConv


class MoEExpert(nn.Module):
    """单个专家网络"""

    def __init__(self, nfeat, nhid, out):
        super(MoEExpert, self).__init__()
        self.gc1 = ChebConv(nfeat, nhid, K=2, normalization="sym")
        self.gc2 = ChebConv(nhid, out, K=2, normalization="sym")

    def forward(self, x, adj):
        x1 = self.gc1(x, adj)
        x1 = F.relu(x1)
        x2 = self.gc2(x1, adj)
        x2 = F.relu(x2)
        return x2


class MoEGate(nn.Module):
    """门控网络"""
    def __init__(self, input_dim, num_experts, temperature=1.0):
        super(MoEGate, self).__init__()
        self.gate_network = nn.Linear(input_dim, num_experts)
        self.temperature = temperature
        self.num_experts = num_experts

    def forward(self, x):
        # 计算专家权重
        gate_scores = self.gate_network(x) / self.temperature
        expert_weights = F.softmax(gate_scores, dim=-1)
        return expert_weights


class MoEGCN(nn.Module):
    """MOE-GCN模型"""

    def __init__(self, nfeat, nhid, out, num_experts=4, top_k=2, expert_hidden=150, aux_loss_weight=0.01):
        super(MoEGCN, self).__init__()
        self.num_experts = num_experts
        self.top_k = top_k

        # 创建专家池
        self.experts = nn.ModuleList([
            MoEExpert(nfeat, expert_hidden, out) for _ in range(num_experts)
        ])

        # 门控网络
        self.gate = MoEGate(nfeat, num_experts)

        # 负载均衡损失相关
        self.aux_loss_weight = aux_loss_weight

    def forward(self, x, adj):
        # 获取专家权重 [batch_size, num_experts]
        expert_weights = self.gate(x)

        # 选择top-k专家
        topk_weights, topk_indices = torch.topk(expert_weights, self.top_k, dim=-1)
        topk_weights = F.softmax(topk_weights, dim=-1)

        # 初始化输出
        output = torch.zeros(x.size(0), self.experts[0].gc2.out_channels, device=x.device)

        # 计算负载均衡损失
        aux_loss = self.calculate_aux_loss(expert_weights, topk_indices)

        # 聚合专家输出
        expert_mask = torch.zeros_like(expert_weights)
        expert_mask.scatter_(1, topk_indices, 1)

        for i, expert in enumerate(self.experts):
            # 只计算被选中的专家
            mask = expert_mask[:, i].bool()
            if mask.any():
                expert_out = expert(x, adj)
                # 加权求和
                weight_mask = (expert_weights[:, i] * mask.float()).unsqueeze(1)
                output += expert_out * weight_mask

        return output, aux_loss

    def calculate_aux_loss(self, expert_weights, topk_indices):
        """计算负载均衡辅助损失"""
        # 专家选择频率
        expert_mask = torch.zeros_like(expert_weights)
        expert_mask.scatter_(1, topk_indices, 1)

        # 专家负载
        load = expert_mask.float().mean(0)  # [num_experts]

        # 门控权重均值
        gate_mean = expert_weights.mean(0)  # [num_experts]

        # 负载均衡损失
        aux_loss = (load * gate_mean).sum() * self.aux_loss_weight
        return aux_loss