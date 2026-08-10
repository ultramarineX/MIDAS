import torch
import torch.nn as nn
import torch.nn.functional as F


class Discriminator(nn.Module):
    def __init__(self, hidden_size):
        super(Discriminator, self).__init__()
        self.fc1 = nn.Linear(hidden_size * 2, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)

    def forward(self, input1, input2):
        input = torch.cat((input1, input2), dim=-1)
        output = F.relu(self.fc1(input))
        output = F.relu(self.fc2(output))
        output = self.fc3(output)
        return output


class JSDLoss(torch.nn.Module):
    """Jensen-Shannon divergence based mutual information estimator."""

    def __init__(self):
        super(JSDLoss, self).__init__()

    def forward(self, pos, neg):
        pos = -F.softplus(-pos)
        neg = F.softplus(neg)
        jsd_loss = (neg - pos).mean()
        return jsd_loss


class KLLoss(torch.nn.Module):
    """KL divergence between a diagonal Gaussian and the standard normal prior."""

    def __init__(self, d_model):
        super(KLLoss, self).__init__()
        self.d_model = d_model

    def forward(self, mu, logvar):
        kl_loss = -0.5 * torch.sum(1 + logvar - mu ** 2 - logvar.exp(), dim=-1).reshape(-1)
        kl_loss = kl_loss.mean()
        return kl_loss / self.d_model
