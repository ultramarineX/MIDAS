import datetime

import config
from model.model import TVA_fusion
from util.common import check_dir
from train.train import evaluate


def column_means(matrix):
    if not matrix or not matrix[0]:
        return []

    num_rows = len(matrix)
    num_cols = len(matrix[0])

    col_sums = [0] * num_cols
    for row in matrix:
        for col_index in range(num_cols):
            col_sums[col_index] += row[col_index]

    return [col_sum / num_rows for col_sum in col_sums]


def robust_eval(name, dataset, seed_list, missing_rate_list, check, result_path):
    """Evaluate the trained model under different missing rates.

    `check` is the metric used to select the checkpoint (e.g. 'Loss' or 'MAE').
    """
    model = TVA_fusion(config=config)
    model.to(config.DEVICE)

    with open(result_path, 'w') as file:
        total_result_list = []
        for cur_rate in missing_rate_list:
            print("Missing rate:", cur_rate)
            test_results_list = []
            for cur_seed in seed_list:
                model.load_model(name=name + '_best_', metric=check, dataset=dataset, seed=cur_seed)
                config.missing_rate_eval_test = cur_rate
                result, loss = evaluate(model=model, dataset=dataset, seed=cur_seed, config=config)
                test_results_list.append(result)

            file.write(f'Missing rate: {cur_rate}\n')
            if dataset == 'sims':
                file.write('seed, Acc-2, F1, Acc-3, Acc-5, MAE, Corr\n')
                metric_matrix = []

                for s, test_results in zip(seed_list, test_results_list):
                    row = [test_results['Mult_acc_2'], test_results['F1'], test_results['Mult_acc_3'],
                           test_results['Mult_acc_5'], test_results['MAE'], test_results['Corr']]
                    metric_matrix.append(row)
                    file.write('{},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}\n'.format(s, *row))

                avg_result = column_means(metric_matrix)
                file.write('average,{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}\n'.format(*avg_result))
                file.write('-----------------------------------------------------------\n')
                total_result_list.append(avg_result)
            else:
                file.write('seed, Acc-2(NP/NN), F1(NP/NN), Acc-5, Acc-7, MAE, Corr\n')
                metric_matrix = []

                for s, test_results in zip(seed_list, test_results_list):
                    row = [test_results['Non0_acc_2'], test_results['Has0_acc_2'],
                           test_results['Non0_F1'], test_results['Has0_F1'],
                           test_results['Mult_acc_5'], test_results['Mult_acc_7'],
                           test_results['MAE'], test_results['Corr']]
                    metric_matrix.append(row)
                    file.write('{},{:.4f}/{:.4f},{:.4f}/{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}\n'.format(s, *row))

                avg_result = column_means(metric_matrix)
                file.write('average,{:.4f}/{:.4f},{:.4f}/{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}\n'.format(*avg_result))
                file.write('-----------------------------------------------------------\n')
                total_result_list.append(avg_result)

        final_avg = column_means(total_result_list)
        file.write('Final average over all missing rates:\n')
        file.write(','.join([f'{x:.4f}' for x in final_avg]) + '\n')
        print('Final average over all missing rates:', final_avg)


if __name__ == '__main__':
    dataset = config.dataset
    if dataset == 'mosi':
        result_dir = config.MOSI.result_path
    elif dataset == 'mosei':
        result_dir = config.MOSEI.result_path
    elif dataset == 'sims':
        result_dir = config.SIMS.result_path
    check_dir(result_dir)
    result_path = result_dir + 'robust-' + datetime.datetime.now().strftime('%Y-%m-%d-%H%M') + '.csv'

    seed_list = config.seed_list
    check = config.PARAM.downStream.check_list[0]
    missing_rate_list = [0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    robust_eval('TVA_fusion', dataset, seed_list, missing_rate_list, check, result_path)
