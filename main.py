import datetime

import config
from train.train import TVA_train_fusion, TVA_test_fusion
from util.common import check_dir, set_random_seed

if __name__ == '__main__':
    dataset = config.dataset
    # metrics used to select the best checkpoint
    check_list = config.PARAM.downStream.check_list
    check = config.PARAM.downStream.check
    if dataset == 'mosi':
        result_dir = config.MOSI.result_path
    elif dataset == 'mosei':
        result_dir = config.MOSEI.result_path
    elif dataset == 'sims':
        result_dir = config.SIMS.result_path
    check_dir(result_dir)

    seed_list = config.seed_list
    result_M = {}
    for seed in seed_list:
        config.seed = seed

        set_random_seed(seed)
        print("seed is fixed to {}".format(seed))
        print('TVA_fusion')
        TVA_train_fusion('TVA_fusion', dataset=dataset, check=check, seed=seed, config=config)
        result_M[seed] = TVA_test_fusion('TVA_fusion', dataset=dataset, check_list=check_list, seed=seed, config=config)

    result_path = result_dir + datetime.datetime.now().strftime('%Y-%m-%d-%H%M') + '.csv'
    with open(result_path, 'w') as file:
        for m in check_list:
            file.write('Evaluation metric:%s\n' % m)
            for index, result in enumerate([result_M]):
                if dataset == 'sims':
                    file.write('seed,acc_2,F1,acc_3,acc_5,MAE,Corr\n')
                    for s in seed_list:
                        log = '%s,%s,%s,%s,%s,%s,%s\n' % (s,
                                                          result[s][m]['Mult_acc_2'],
                                                          result[s][m]['F1'],
                                                          result[s][m]['Mult_acc_3'],
                                                          result[s][m]['Mult_acc_5'],
                                                          result[s][m]['MAE'],
                                                          result[s][m]['Corr'])
                        file.write(log)
                    file.write('-----------------------------------------------\n')
                elif dataset in ['mosi', 'mosei']:
                    file.write('seed,Has0_acc_2,Non0_acc_2,Has0_F1,Non0_F1,Mult_acc_5,Mult_acc_7,MAE,Corr\n')
                    for s in seed_list:
                        log = '%s,%s,%s,%s,%s,%s,%s,%s,%s\n' % (s,
                                                                result[s][m]['Has0_acc_2'],
                                                                result[s][m]['Non0_acc_2'],
                                                                result[s][m]['Has0_F1'],
                                                                result[s][m]['Non0_F1'],
                                                                result[s][m]['Mult_acc_5'],
                                                                result[s][m]['Mult_acc_7'],
                                                                result[s][m]['MAE'],
                                                                result[s][m]['Corr'])
                        file.write(log)
                    file.write('-----------------------------------------------\n')
