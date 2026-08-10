import torch

seed_list = [1111, 1112, 1113]
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
dataset = 'mosi'  # 'mosi' / 'mosei' / 'sims'
USEROBERTA = False
missing_rate_eval_test = 0.5


class PARAM:
    class path:
        model_path = 'ckpt'

    class downStream:
        # metrics used to select the best checkpoint
        if dataset == 'sims':
            check_list = ['MAE']  # sims: ['MAE', 'Mult_acc_2', 'Mult_acc_3', 'Mult_acc_5']
        else:
            check_list = ['Loss']  # mosi/mosei: ['Has0_acc_2', 'Non0_acc_2', 'Mult_acc_5', 'Mult_acc_7']

        check = {m: 10000 if m in ['Loss', 'MAE'] else 0 for m in check_list}

        # model parameters
        use_reg = True
        bert_finetune = True
        audio_encoder_fea_dim = 128
        vision_encoder_fea_dim = 128
        text_fea_dim = 768
        d_model = 128
        drop_out = 0.0
        t_drop_out = 0.1
        a_drop_out = 0.0
        v_drop_out = 0.0
        vision_nhead = 8
        audio_nhead = 8
        vision_tf_num_layers = 2
        audio_tf_num_layers = 2
        fusion_depth = 2

    class TVAExp_fusion:
        batch_size = 32
        lr_bert = 1e-5
        decay_bert = 1e-4
        decay_other = 1e-3
        if dataset == "mosei":
            epoch = 20
            lr_other = 1e-3
        elif dataset == 'sims':
            epoch = 100
            lr_other = 1e-3
        else:
            epoch = 100
            lr_other = 2e-3


class MOSI:
    raw_data_path = '/path/to/MOSI/Processed/unaligned_50.pkl'
    encoder_path = 'ckpt/MOSI/'
    result_path = 'result/MOSI/'
    LOGPATH = 'log/MOSI/'
    vision_fea_dim = 20
    video_seq_len = 500
    audio_fea_dim = 5
    audio_seq_len = 375


class MOSEI:
    raw_data_path = '/path/to/MOSEI/Processed/unaligned_50.pkl'
    encoder_path = 'ckpt/MOSEI/'
    result_path = 'result/MOSEI/'
    LOGPATH = 'log/MOSEI/'
    vision_fea_dim = 35
    video_seq_len = 500
    audio_fea_dim = 74
    audio_seq_len = 50


class SIMS:
    raw_data_path = '/path/to/SIMS/Processed/unaligned_39.pkl'
    encoder_path = 'ckpt/SIMS/'
    result_path = 'result/SIMS/'
    LOGPATH = 'log/SIMS/'
    vision_fea_dim = 709
    video_seq_len = 55
    audio_fea_dim = 33
    audio_seq_len = 400
