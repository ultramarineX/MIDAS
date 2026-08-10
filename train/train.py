import datetime

import torch
from tqdm import tqdm

import config as default_config
from model.model import TVA_fusion
from dataloader.mosi import MOSIDataloader
from dataloader.mosei import MOSEIDataloader
from dataloader.sims import SIMSDataloader

from util.metrics import Metrics
from util.common import check_dir, write_log, check_and_save
from util.scheduler import get_scheduler


def TVA_train_fusion(name, dataset=None, check=None, seed=None, config=default_config):
    if check is None:
        check = {'Loss': 10000, 'MAE': 100, 'ACC': 0}
    else:
        check = check.copy()
    metrics = Metrics()

    model = TVA_fusion(config=config)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"total parameters: {total_params}, trainable_params: {trainable_params}")

    device = config.DEVICE
    dataset = config.dataset
    batch_size = config.PARAM.TVAExp_fusion.batch_size
    total_epoch = config.PARAM.TVAExp_fusion.epoch
    lr_bert = config.PARAM.TVAExp_fusion.lr_bert
    lr_other = config.PARAM.TVAExp_fusion.lr_other
    decay_bert = config.PARAM.TVAExp_fusion.decay_bert
    decay_other = config.PARAM.TVAExp_fusion.decay_other
    use_bert_finetune = config.PARAM.downStream.bert_finetune

    if dataset == 'mosi':
        train_data = MOSIDataloader('train', batch_size=batch_size)
        log_dir = config.MOSI.LOGPATH
    elif dataset == 'mosei':
        train_data = MOSEIDataloader('train', batch_size=batch_size)
        log_dir = config.MOSEI.LOGPATH
    elif dataset == 'sims':
        train_data = SIMSDataloader('train', batch_size=batch_size)
        log_dir = config.SIMS.LOGPATH
    check_dir(log_dir)
    log_path = log_dir + "TVA_experiment." + datetime.datetime.now().strftime('%Y-%m-%d-%H%M') + '.log'

    if use_bert_finetune:
        bert_no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
        bert_params = list(model.text_encoder.named_parameters())

        bert_params_decay = [p for n, p in bert_params if not any(nd in n for nd in bert_no_decay)]
        bert_params_no_decay = [p for n, p in bert_params if any(nd in n for nd in bert_no_decay)]
        model_params_other = [p for n, p in list(model.named_parameters()) if 'text_encoder' not in n]

        optimizer_grouped_parameters = [
            {'params': bert_params_decay, 'weight_decay': decay_bert, 'lr': lr_bert},
            {'params': bert_params_no_decay, 'weight_decay': 0.0, 'lr': lr_bert},
            {'params': model_params_other, 'weight_decay': decay_other, 'lr': lr_other}
        ]
        optimizer = torch.optim.Adam(optimizer_grouped_parameters)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr_other, weight_decay=decay_other)
    scheduler = get_scheduler(optimizer, total_epoch)
    model.to(device)

    # loss weights
    w_kld = 0.05
    w_pred = 0.1
    save_start_epoch = 1
    for epoch in range(1, total_epoch + 1):

        model.train()
        bar = tqdm(train_data, disable=False)

        for index, sample in enumerate(bar):

            optimizer.zero_grad()

            pred, task_loss, kld_loss, pred_loss, sim_loss, recon_loss, z_all, label = model(sample, return_loss=True)

            # warm up the similarity / reconstruction terms in the first 10% epochs
            if epoch < 0.1 * total_epoch:
                w_sim = 0.1 * epoch
                w_rec = 0.1 * epoch
            else:
                w_sim = 1.0
                w_rec = 1.0
            loss = task_loss + w_kld * kld_loss + w_pred * pred_loss + w_sim * sim_loss + w_rec * recon_loss

            bar.set_description(
                "Epoch:%d|Loss:%.5f|Task_Loss:%.5f|KLD_loss:%.5f|Pred_loss:%.5f|Sim_loss:%.5f|Recon_loss:%.5f" %
                (epoch, loss, task_loss.item(), kld_loss.item(), pred_loss.item(), sim_loss.item(), recon_loss.item()))

            loss.backward()
            optimizer.step()
            scheduler.step()

        result, result_loss = evaluate(model, dataset, metrics, 'valid', seed, config)
        result1, result_loss1 = evaluate(model, dataset, metrics, None, seed, config)

        if dataset == 'sims':
            log1 = 'TVA_Valid\n\tacc_2/F1: %s/%s\n\tacc_3:%s\n\tacc_5:%s\n\tMAE:%s\n\tCorr:%s\n\tCM:%s\n\tLoss:%s\n' \
                '---------------------------------------' % \
                (result['Mult_acc_2'], result['F1'], result['Mult_acc_3'],
                    result['Mult_acc_5'], result['MAE'], result['Corr'], result['CM'], result_loss)

            log2 = 'TVA_Test\n\tacc_2/F1: %s/%s\n\tacc_3:%s\n\tacc_5:%s\n\tMAE:%s\n\tCorr:%s\n\tCM:%s\n\tLoss:%s\n' \
                '----------------------------------------' % \
                (result1['Mult_acc_2'], result1['F1'], result1['Mult_acc_3'],
                    result1['Mult_acc_5'], result1['MAE'], result1['Corr'], result['CM'], result_loss1)

        elif dataset in ['mosi', 'mosei']:
            log1 = 'TVA_Valid\n\tNon0_acc_2/Has0_acc_2: %s/%s\n\tNon0_F1/Has0_F1: %s/%s\n\t' \
                'Non0_CM:%s\n\tHas0_CM:%s\n\tMult_acc_5:%s\n\tMult_acc_7:%s\n\tMAE:%s\n\tCorr:%s\n\tLoss:%s\n' \
                '------------------------------------------' % \
                (result['Non0_acc_2'], result['Has0_acc_2'], result['Non0_F1'], result['Has0_F1'], result['Non0_CM'], result['Has0_CM'],
                result['Mult_acc_5'], result['Mult_acc_7'], result['MAE'], result['Corr'], result_loss)

            log2 = 'TVA_Test\n\tNon0_acc_2/Has0_acc_2: %s/%s\n\tNon0_F1/Has0_F1: %s/%s\n\t' \
                'Non0_CM:%s\n\tHas0_CM:%s\n\tMult_acc_5:%s\n\tMult_acc_7:%s\n\tMAE:%s\n\tCorr:%s\n\tLoss:%s\n' \
                '------------------------------------------' % \
                (result1['Non0_acc_2'], result1['Has0_acc_2'], result1['Non0_F1'], result1['Has0_F1'], result1['Non0_CM'], result1['Has0_CM'],
                result1['Mult_acc_5'], result1['Mult_acc_7'], result1['MAE'], result1['Corr'], result_loss1)

        print(log1)
        print(log2)
        write_log(log1, path=log_path)
        write_log(log2, path=log_path)

        if epoch > save_start_epoch:
            check = check_and_save(model, dataset, result, check, seed, save_model=True, name=name)


def evaluate(model, dataset=None, metrics=None, eval_data=None, seed=None, config=default_config):
    batch_size = config.PARAM.TVAExp_fusion.batch_size
    with torch.no_grad():
        model.eval()
        device = config.DEVICE
        if eval_data is None:
            eval_data = 'test'
        if dataset == 'mosi':
            eval_data = MOSIDataloader(eval_data, batch_size=batch_size, seed=seed, shuffle=False)
        elif dataset == 'mosei':
            eval_data = MOSEIDataloader(eval_data, batch_size=batch_size, seed=seed, shuffle=False)
        elif dataset == 'sims':
            eval_data = SIMSDataloader(eval_data, batch_size=batch_size, seed=seed, shuffle=False)
        if metrics is None:
            metrics = Metrics()
        pred = []
        truth = []
        loss = 0
        bar = tqdm(eval_data, disable=True)
        for index, sample in enumerate(bar):
            label = sample['labels']['M'].to(device)
            _pred, _loss, _, _, _, _, _, _ = model(sample, return_loss=True, train_flag=False)
            pred.append(_pred)
            truth.append(label)
            loss += _loss.item() * config.PARAM.TVAExp_fusion.batch_size

        pred = torch.cat(pred).to(torch.device('cpu')).squeeze()
        truth = torch.cat(truth).to(torch.device('cpu'))
        if dataset == 'sims':
            eval_results = metrics.eval_sims_regression(truth, pred)
        elif dataset in ['mosi', 'mosei']:
            eval_results = metrics.eval_mosei_regression(truth, pred)
        eval_results['Loss'] = loss / len(eval_data)
        model.train()

    return eval_results, loss / len(eval_data)


def TVA_test_fusion(name, dataset=None, check_list=None, seed=None, config=default_config):
    if check_list is None:
        check_list = ['Has0_F1_score', 'MAE']
    if not isinstance(check_list, list):
        check_list = [check_list]

    model = TVA_fusion(config=config)

    device = config.DEVICE
    model.to(device)
    check_result = {}
    print('Evaluating model:')
    for check in check_list:
        print('Result for best ' + check)

        model.load_model(name=name + '_best_', metric=check, dataset=dataset, seed=seed)
        result, loss = evaluate(model=model, dataset=dataset, seed=seed, config=config)
        check_result[check] = {}
        for key in result.keys():
            check_result[check][key] = result[key]

        if dataset == 'sims':
            log = 'TVA_Test_Result\n\tacc_2/F1: %s/%s\n\tacc_3:%s\n\tacc_5:%s\n\tMAE:%s\n\tCorr:%s\n\tCM:%s\n\tLoss:%s\n' \
                '---------------------------------------' % \
                (result['Mult_acc_2'], result['F1'], result['Mult_acc_3'], result['Mult_acc_5'], result['MAE'], result['Corr'], result['CM'], loss)

        elif dataset in ['mosi', 'mosei']:
            log = 'TVA_Test_Result\n\tNon0_acc_2/Has0_acc_2: %s/%s\n\tNon0_F1/Has0_F1: %s/%s\n\t' \
                'Non0_CM:%s\n\tHas0_CM:%s\n\tMult_acc_5:%s\n\tMult_acc_7:%s\n\tMAE:%s\n\tCorr:%s\n\tLoss:%s\n' \
                '------------------------------------------' % \
                (result['Non0_acc_2'], result['Has0_acc_2'], result['Non0_F1'], result['Has0_F1'], result['Non0_CM'], result['Has0_CM'],
                result['Mult_acc_5'], result['Mult_acc_7'], result['MAE'], result['Corr'], loss)

        print(log)

    return check_result
