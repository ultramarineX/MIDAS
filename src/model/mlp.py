import torch.nn as nn


class Projector(nn.Module):
    """MLP projector with GELU activations, followed by layer normalization."""

    def __init__(self, input_size, hidden_size, output_size, drop_out=0.1):
        super(Projector, self).__init__()

        module_list = []
        for i, h in enumerate(hidden_size):
            if i == 0:
                module_list.append(nn.Linear(input_size, h))
            else:
                module_list.append(nn.Linear(hidden_size[i - 1], h))
            module_list.append(nn.GELU())
        module_list.append(nn.Linear(hidden_size[-1], output_size))

        self.MLP = nn.Sequential(*module_list)
        self.layernorm = nn.LayerNorm(output_size)
        self.drop = nn.Dropout(p=drop_out)

    def forward(self, x):
        x = self.drop(x)
        x = self.MLP(x)
        x = self.layernorm(x)
        return x


class Classifier(nn.Module):
    """MLP classification / regression head with GELU activations."""

    def __init__(self, input_size, hidden_size, output_size, drop_out=0.0):
        super(Classifier, self).__init__()
        module_list = []
        for i, h in enumerate(hidden_size):
            if i == 0:
                module_list.append(nn.Linear(input_size, h))
            else:
                module_list.append(nn.Linear(hidden_size[i - 1], h))
            module_list.append(nn.GELU())
        module_list.append(nn.Linear(hidden_size[-1], output_size))

        self.MLP = nn.Sequential(*module_list)

    def forward(self, x):
        x = self.MLP(x)
        return x
