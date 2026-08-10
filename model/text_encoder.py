from transformers import RobertaTokenizer, RobertaModel, BertModel, BertTokenizer
from model.mlp import Projector
import torch
from torch import nn
import config as default_config


class TextEncoder(nn.Module):
    def __init__(self, use_finetune=None, fea_size=None, proj_fea_dim=None, drop_out=None, config=default_config):
        super(TextEncoder, self).__init__()

        self.with_projector=False
        if fea_size is None:
            fea_size = config.PARAM.downStream.text_fea_dim
        if proj_fea_dim is None:
            proj_fea_dim = config.PARAM.downStream.d_model
        if drop_out is None:
            drop_out = config.PARAM.downStream.t_drop_out
        if use_finetune is None:
            self.use_finetune = config.PARAM.downStream.bert_finetune
        if config.dataset == 'sims':
            if config.USEROBERTA:
                self.tokenizer = RobertaTokenizer.from_pretrained('hfl/chinese-roberta-wwm-ext')
                self.extractor = RobertaModel.from_pretrained('hfl/chinese-roberta-wwm-ext')
            else:
                self.tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
                self.extractor = BertModel.from_pretrained('bert-base-chinese')
        else:
            if config.USEROBERTA:
                self.tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
                self.extractor = RobertaModel.from_pretrained('roberta-base')
            else:
                self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
                self.extractor = BertModel.from_pretrained('bert-base-uncased')
        if fea_size != proj_fea_dim:
            self.with_projector = True
            self.projector = Projector(fea_size, [proj_fea_dim*2], proj_fea_dim, drop_out)
        self.device = config.DEVICE

    def forward(self, text, device=None):
        if device is None:
            device = self.device

        input_ids, input_mask, segment_ids = text[:,0,:].long(), text[:,1,:].float(), text[:,2,:].long()
        if self.use_finetune:
            output = self.extractor(input_ids=input_ids, attention_mask=input_mask, token_type_ids=segment_ids)  # Models outputs are now tuples
        else:
            with torch.no_grad():
                output = self.extractor(input_ids=input_ids, attention_mask=input_mask, token_type_ids=segment_ids)

        x = output['last_hidden_state']
        x_mean = output['pooler_output']  # CLS token as the sentence-level feature
        if self.with_projector:
            x = self.projector(x)
            x_mean = self.projector(x_mean)
        mask_expanded = (input_mask).float().unsqueeze(-1).expand(x.size())
        x = x * mask_expanded
        return x, x_mean
