import torch
from torch import nn

import config as default_config
from model.text_encoder import TextEncoder
from model.vision_encoder import VisionEncoder
from model.audio_encoder import AudioEncoder
from model.mlp import Projector, Classifier
from model.uncertain_fusion import UncertaintyAwareFusion
from util.losses import JSDLoss, Discriminator, KLLoss
from util.common import check_dir


class MI_Encoder(nn.Module):
    """Variational encoder producing the mean and log-variance of a Gaussian latent."""

    def __init__(self, input_dim, hidden_dim, output_dim, dropout):
        super(MI_Encoder, self).__init__()
        self.encoder_mu = Projector(input_dim, hidden_dim, output_dim, dropout)
        self.encoder_logvar = Projector(input_dim, hidden_dim, output_dim, dropout)

    def forward(self, x):
        mu = self.encoder_mu(x)
        logvar = self.encoder_logvar(x)
        return mu, logvar


class TVA_fusion(nn.Module):
    def __init__(self, name=None, encoder_fea_dim=None, d_model=None, depth=3, drop_out=None, config=default_config):
        super(TVA_fusion, self).__init__()
        self.config = config
        if d_model is None:
            d_model = config.PARAM.downStream.d_model
        if drop_out is None:
            drop_out = config.PARAM.downStream.drop_out
        if depth is None:
            depth = config.PARAM.downStream.fusion_depth

        self.dataset = config.dataset
        self.model_path = config.PARAM.path.model_path + '/'
        check_dir(self.model_path)

        # modality feature extractors
        self.text_encoder = TextEncoder(config=config)
        self.vision_encoder = VisionEncoder(config=config)
        self.audio_encoder = AudioEncoder(config=config)

        # feature disentanglement (shared / exclusive)
        proj_hidden = [int(d_model * 2), int(d_model)]
        self.encoder_s = MI_Encoder(d_model, proj_hidden, int(d_model / 2), drop_out)
        self.encoder_t = MI_Encoder(d_model, proj_hidden, int(d_model / 2), drop_out)
        self.encoder_a = MI_Encoder(d_model, proj_hidden, int(d_model / 2), drop_out)
        self.encoder_v = MI_Encoder(d_model, proj_hidden, int(d_model / 2), drop_out)

        # unimodal sentiment classifiers on the shared latents
        cls_hidden = [int(d_model / 4)]
        self.classifier_t = nn.Linear(int(d_model / 2), 2)
        self.classifier_a = nn.Linear(int(d_model / 2), 2)
        self.classifier_v = nn.Linear(int(d_model / 2), 2)

        # reconstruction projectors
        self.linear_t = Projector(d_model, cls_hidden, d_model, drop_out)
        self.linear_a = Projector(d_model, cls_hidden, d_model, drop_out)
        self.linear_v = Projector(d_model, cls_hidden, d_model, drop_out)

        # uncertainty-aware fusion
        self.uncertain_fusion = UncertaintyAwareFusion(embed_dim=int(d_model / 2), mapping='sigmoid',
                                                       uncertainty='entropy', fusion='attn', num_heads=8, tau=10.0)

        # prediction head
        classifier_hidden = [int(d_model), int(d_model / 2)]
        self.TVA_decoder = Classifier(int(d_model * 3), classifier_hidden, 1, 0.0)

        self.device = config.DEVICE
        self.batch_size = config.PARAM.TVAExp_fusion.batch_size
        self.criterion = torch.nn.MSELoss()
        self.kl_loss = KLLoss(d_model)
        self.discri = Discriminator(int(d_model / 2))
        self.jsd_criterion = JSDLoss()
        self.cross_entropy = torch.nn.CrossEntropyLoss()

    def reparameterization(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        if self.training:
            eps = torch.randn_like(std)
            res = mu + std * eps
        else:
            res = mu
        return res

    def binary_label(self, label):
        if self.dataset == 'sims':
            return (label > 0).long()
        else:
            return (label >= 0).long()

    def forward(self, sample, return_loss=True, train_flag=True, device=None):
        if device is None:
            device = self.device

        ### Feature extraction ###
        # complete data
        text = sample['text'].to(device)
        vision = sample['vision'].to(device)
        audio = sample['audio'].to(device)
        # incomplete data
        text_m = sample['text_m'].to(device)
        vision_m = sample['vision_m'].to(device)
        audio_m = sample['audio_m'].to(device)
        # multimodal label
        label = sample['labels']['M'].to(device).squeeze()

        key_padding_mask_V, key_padding_mask_A = (sample['vision_padding_mask'].to(device),
                                                  sample['audio_padding_mask'].to(device))

        ### Modality encoding ###
        # *_embed_all keeps the sequence dimension, *_embed is the global (pooled) feature
        t_embed_all_m, t_embed_m = self.text_encoder(text_m, device=device)
        a_embed_all_m, a_embed_m = self.audio_encoder(audio_m, key_padding_mask=key_padding_mask_A, device=device)
        v_embed_all_m, v_embed_m = self.vision_encoder(vision_m, key_padding_mask=key_padding_mask_V, device=device)

        t_embed_all, t_embed = self.text_encoder(text, device=device)
        a_embed_all, a_embed = self.audio_encoder(audio, key_padding_mask=key_padding_mask_A, device=device)
        v_embed_all, v_embed = self.vision_encoder(vision, key_padding_mask=key_padding_mask_V, device=device)

        ### Feature disentanglement ###
        mu_ts, logvar_ts = self.encoder_s(t_embed_m)
        z_ts = self.reparameterization(mu_ts, logvar_ts)
        mu_as, logvar_as = self.encoder_s(a_embed_m)
        z_as = self.reparameterization(mu_as, logvar_as)
        mu_vs, logvar_vs = self.encoder_s(v_embed_m)
        z_vs = self.reparameterization(mu_vs, logvar_vs)

        mu_te, logvar_te = self.encoder_t(t_embed_m)
        z_te = self.reparameterization(mu_te, logvar_te)
        mu_ae, logvar_ae = self.encoder_a(a_embed_m)
        z_ae = self.reparameterization(mu_ae, logvar_ae)
        mu_ve, logvar_ve = self.encoder_v(v_embed_m)
        z_ve = self.reparameterization(mu_ve, logvar_ve)

        ### Incomplete data reconstruction ###
        recon_t = self.linear_t(torch.cat((z_te, z_ts), dim=-1))
        recon_a = self.linear_a(torch.cat((z_ae, z_as), dim=-1))
        recon_v = self.linear_v(torch.cat((z_ve, z_vs), dim=-1))
        recon_loss_t = self.criterion(recon_t, t_embed)
        recon_loss_a = self.criterion(recon_a, a_embed)
        recon_loss_v = self.criterion(recon_v, v_embed)
        recon_loss = (recon_loss_t + recon_loss_a + recon_loss_v) / 3

        ### Difference (KL divergence) loss ###
        kld_loss_t = self.kl_loss(mu_ts, logvar_ts) + self.kl_loss(mu_te, logvar_te)
        kld_loss_a = self.kl_loss(mu_as, logvar_as) + self.kl_loss(mu_ae, logvar_ae)
        kld_loss_v = self.kl_loss(mu_vs, logvar_vs) + self.kl_loss(mu_ve, logvar_ve)
        diff_loss = (kld_loss_t + kld_loss_a + kld_loss_v) / 6

        ### Unimodal prediction loss on the shared latents ###
        logits_t = self.classifier_t(z_ts)  # [B, 2]
        logits_a = self.classifier_a(z_as)
        logits_v = self.classifier_v(z_vs)
        label_cls = self.binary_label(label)
        pred_loss_t = self.cross_entropy(logits_t, label_cls)
        pred_loss_a = self.cross_entropy(logits_a, label_cls)
        pred_loss_v = self.cross_entropy(logits_v, label_cls)
        pred_loss = (pred_loss_t + pred_loss_a + pred_loss_v) / 3

        ### JSD-based similarity loss (minimax mutual information objective) ###
        pos1 = self.discri(z_ts, z_as)
        pos2 = self.discri(z_as, z_vs)
        pos3 = self.discri(z_vs, z_ts)
        neg1 = self.discri(z_ts, z_te)
        neg2 = self.discri(z_as, z_ae)
        neg3 = self.discri(z_vs, z_ve)
        sim_loss1 = self.jsd_criterion(pos1, neg1) + self.jsd_criterion(pos1, neg2)
        sim_loss2 = self.jsd_criterion(pos2, neg2) + self.jsd_criterion(pos2, neg3)
        sim_loss3 = self.jsd_criterion(pos3, neg3) + self.jsd_criterion(pos3, neg1)
        sim_loss = (sim_loss1 + sim_loss2 + sim_loss3) / 3

        ### Uncertainty-aware fusion ###
        tokens = [z_ts, z_as, z_vs, z_te, z_ae, z_ve]
        logvar_list = [logvar_ts, logvar_as, logvar_vs, logvar_te, logvar_ae, logvar_ve]
        out = self.uncertain_fusion(tokens, logvar_list)
        pred_embed = out['fused']

        ### Prediction ###
        pred = self.TVA_decoder(pred_embed).squeeze(-1)
        task_loss = self.criterion(pred, label)

        z_all = (z_ts, z_as, z_vs, z_te, z_ae, z_ve)

        return pred, task_loss, diff_loss, pred_loss, sim_loss, recon_loss, z_all, label

    def _ckpt_path(self, name, metric, dataset, seed):
        dataset_dir = {'mosi': 'MOSI', 'mosei': 'MOSEI', 'sims': 'SIMS'}[dataset]
        return self.model_path + dataset_dir + '/' + str(seed) + '/' + name + metric + '.ckpt'

    def save_model(self, name, metric, dataset, seed):
        model_path = self._ckpt_path(name, metric, dataset, seed)
        check_dir(model_path.rsplit('/', 1)[0])
        print('model saved at:')
        print(model_path)
        torch.save(self.state_dict(), model_path)

    def load_model(self, name, metric, dataset, seed):
        model_path = self._ckpt_path(name, metric, dataset, seed)
        print('model loaded from:', model_path)
        self.load_state_dict(torch.load(model_path, map_location=self.device))
