import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score


def multiclass_acc(y_true, y_pred):
    """
    Compute the multiclass accuracy w.r.t. groundtruth
    :param y_pred: Float array representing the predictions, dimension (N,)
    :param y_true: Float/int array representing the groundtruth classes, dimension (N,)
    :return: Classification accuracy
    """
    return np.sum(np.round(y_pred) == np.round(y_true)) / float(len(y_true))

def get_confusion_matrix(y_true, y_pred):
    """
    Print the confusion matrix for multiclass classification.
    :param y_pred: Float/int array representing the predicted classes, dimension (N,)
    :param y_true: Float/int array representing the groundtruth classes, dimension (N,)
    :return: None (prints the confusion matrix)
    """
    y_pred_rounded = np.round(y_pred).astype(int)
    y_true_rounded = np.round(y_true).astype(int)
    cm = confusion_matrix(y_true_rounded, y_pred_rounded)
    return cm.tolist()


class Metrics:

    def eval_mosei_regression(self, y_true, y_pred, exclude_zero=False):
        test_preds = y_pred.view(-1).cpu().detach().numpy()
        test_truth = y_true.view(-1).cpu().detach().numpy()

        test_preds_a7 = np.clip(test_preds, a_min=-3., a_max=3.)
        test_truth_a7 = np.clip(test_truth, a_min=-3., a_max=3.)
        test_preds_a5 = np.clip(test_preds, a_min=-2., a_max=2.)
        test_truth_a5 = np.clip(test_truth, a_min=-2., a_max=2.)
        test_preds_a3 = np.clip(test_preds, a_min=-1., a_max=1.)
        test_truth_a3 = np.clip(test_truth, a_min=-1., a_max=1.)

        mae = np.mean(np.absolute(test_preds - test_truth))  # Average L1 distance between preds and truths
        corr = np.corrcoef(test_preds, test_truth)[0][1]
        mult_a7 = multiclass_acc(test_truth_a7, test_preds_a7)
        mult_a5 = multiclass_acc(test_truth_a5, test_preds_a5)
        mult_a3 = multiclass_acc(test_truth_a3, test_preds_a3)

        non_zeros = np.array([i for i, e in enumerate(test_truth) if e != 0])
        non_zeros_binary_truth = (test_truth[non_zeros] > 0)
        non_zeros_binary_preds = (test_preds[non_zeros] > 0)

        non_zeros_acc2 = accuracy_score(non_zeros_binary_truth, non_zeros_binary_preds)
        non_zeros_f1_score = f1_score(non_zeros_binary_truth, non_zeros_binary_preds, average='weighted')
        non_zeros_cm = get_confusion_matrix(non_zeros_binary_truth, non_zeros_binary_preds)

        binary_truth = (test_truth >= 0)
        binary_preds = (test_preds >= 0)
        acc2 = accuracy_score(binary_truth, binary_preds)
        f_score = f1_score(binary_truth, binary_preds, average='weighted')
        cm = get_confusion_matrix(binary_truth, binary_preds)

        eval_results = {
            "Has0_acc_2": round(acc2, 4),
            "Has0_F1": round(f_score, 4),
            "Has0_CM": cm,
            "Non0_acc_2": round(non_zeros_acc2, 4),
            "Non0_F1": round(non_zeros_f1_score, 4),
            "Non0_CM": non_zeros_cm,
            "Mult_acc_5": round(mult_a5, 4),
            "Mult_acc_7": round(mult_a7, 4),
            "MAE": round(mae, 4),
            "Corr": round(corr, 4)
        }
        return eval_results

    def eval_sims_regression(self, y_true, y_pred):
        test_preds = y_pred.view(-1).cpu().detach().numpy()
        test_truth = y_true.view(-1).cpu().detach().numpy()
        test_preds = np.clip(test_preds, a_min=-1., a_max=1.)
        test_truth = np.clip(test_truth, a_min=-1., a_max=1.)

        # two classes{[-1.0, 0.0], (0.0, 1.0]}
        ms_2 = [-1.01, 0.0, 1.01]
        test_preds_a2 = test_preds.copy()
        test_truth_a2 = test_truth.copy()
        for i in range(2):
            test_preds_a2[np.logical_and(test_preds > ms_2[i], test_preds <= ms_2[i + 1])] = i
        for i in range(2):
            test_truth_a2[np.logical_and(test_truth > ms_2[i], test_truth <= ms_2[i + 1])] = i

        # three classes{[-1.0, -0.1], (-0.1, 0.1], (0.1, 1.0]}
        ms_3 = [-1.01, -0.1, 0.1, 1.01]
        test_preds_a3 = test_preds.copy()
        test_truth_a3 = test_truth.copy()
        for i in range(3):
            test_preds_a3[np.logical_and(test_preds > ms_3[i], test_preds <= ms_3[i + 1])] = i
        for i in range(3):
            test_truth_a3[np.logical_and(test_truth > ms_3[i], test_truth <= ms_3[i + 1])] = i

        # five classes{[-1.0, -0.7], (-0.7, -0.1], (-0.1, 0.1], (0.1, 0.7], (0.7, 1.0]}
        ms_5 = [-1.01, -0.7, -0.1, 0.1, 0.7, 1.01]
        test_preds_a5 = test_preds.copy()
        test_truth_a5 = test_truth.copy()
        for i in range(5):
            test_preds_a5[np.logical_and(test_preds > ms_5[i], test_preds <= ms_5[i + 1])] = i
        for i in range(5):
            test_truth_a5[np.logical_and(test_truth > ms_5[i], test_truth <= ms_5[i + 1])] = i

        mae = np.mean(np.absolute(test_preds - test_truth))  # Average L1 distance between preds and truths
        corr = np.corrcoef(test_preds, test_truth)[0][1]
        mult_a2 = multiclass_acc(test_truth_a2, test_preds_a2)
        mult_a3 = multiclass_acc(test_truth_a3, test_preds_a3)
        mult_a5 = multiclass_acc(test_truth_a5, test_preds_a5)
        f_score = f1_score(test_truth_a2, test_preds_a2, average='weighted')
        cm = get_confusion_matrix(test_truth_a2, test_preds_a2)

        eval_results = {
            "Mult_acc_2": round(mult_a2, 4),
            "Mult_acc_3": round(mult_a3, 4),
            "Mult_acc_5": round(mult_a5, 4),
            "F1": round(f_score, 4),
            "MAE": round(mae, 4),
            "Corr": round(corr, 4),  # Correlation Coefficient
            "CM": cm,
        }
        return eval_results