import os
import random
import numpy as np
import torch


def check_dir(path, make_dir=True):
    if not os.path.exists(path):  #
        os.makedirs(path)


def write_log(log, path):
    with open(path, 'a') as f:
        f.writelines(log + '\n')


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)


def check_and_save(model, dataset, result, check, seed, save_model=True, name=None, parallel=False):
    file_name = 'best_'
    if name is not None:
        file_name = name + '_' + file_name
    for key in check.keys():
        if key == 'MAE' or key == 'Loss':
            if check[key] > result[key]:
                if save_model:
                    if parallel:
                        model.module.save_model(file_name, key, dataset, seed)
                    else:
                        model.save_model(file_name, key, dataset, seed)
                check[key] = result[key]
        else:
            if check[key] < result[key]:
                if save_model:
                    if parallel:
                        model.module.save_model(file_name, key, dataset, seed)
                    else:
                        model.save_model(file_name, key, dataset, seed)
                check[key] = result[key]
    return check
