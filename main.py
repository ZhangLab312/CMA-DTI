import torch
import numpy as np
import os
import time
from model import *
import timeit
import argparse
import utils.misc as misc
from dataset.getdataset import preparedataset
from dataset.getdataset import preparedataset1

if __name__ == "__main__":

    """ you can change the hyperparameters here"""
    parser = argparse.ArgumentParser(description='settings')
    parser.add_argument('--batch', type=int, default=64, help='batch size')
    parser.add_argument('--epoch', type=int, default=20, help='epochs')
    parser.add_argument('--dataset', type=str, default="biosnap",
                        choices=["human", "celegans", "bindingdb", "biosnap"], help='select dataset for training')
    parser.add_argument('--cuda', type=int, default=0, help='device,cuda:0,1,2...')
    parser.add_argument('--type', type=str, default="cold_drug", choices=["cold", "random", "cold_drug", "cold_target"],
                        help='cold, random, cold_drug, cold_target')
    parser.add_argument('--output_file', type=str, default="train", help='output file name')
    args = parser.parse_args()

    """CPU or GPU"""
    if torch.cuda.is_available():
        device = torch.device('cuda:' + str(args.cuda))
        print('The code uses GPU...')
    else:
        device = torch.device('cpu')
        print('The code uses CPU!!!')

    config = misc.load_config('./configs/cold.yaml')
    misc.seed_all(config.seed)

    config.lr.weight_decay = 1e-4
    config.lr.decay_interval = 5
    config.lr.lr_decay = 0.5

    endecoder = HierarchyT(**config.settings, device=device)
    classifier = Classifier(**config.settings_cls)
    model = Predictor(endecoder, classifier, device)

    tranloader, validloader, testloader = preparedataset(args.batch, args.type, args.dataset)
    trainer = Trainer(model, float(config.lr.lr), config.lr.weight_decay, args.batch)
    tester = Tester(model)

    AUCs = (
        'Epoch\tTime(sec)\tLoss_train\tAUC_dev\tAUPRC_DEV\tPrecision_test\tRecall_test\t ACC')

    model.to(device)

    """Output files."""
    dir_result = 'output/' + str(args.dataset) + '/result/'
    dir_model = 'output/' + str(args.dataset) + '/model/'
    os.makedirs(dir_result, exist_ok=True)
    os.makedirs(dir_model, exist_ok=True)
    file_AUCs = dir_result + args.output_file + '.txt'
    file_model = dir_model + args.output_file + '.pt'
    with open(file_AUCs, 'w') as f:
        f.write(AUCs + '\n')

    """Start training."""
    print('Training...')
    print(AUCs)
    start = timeit.default_timer()

    max_AUC_dev = 0
    epoch_label = 0

    for epoch in range(1, args.epoch + 1):
        if epoch % config.lr.decay_interval == 0:
            trainer.optimizer.param_groups[0]['lr'] *= config.lr.lr_decay

        loss_train, loss_cls_total = trainer.train(tranloader, device)
        AUC_dev, AUC_clsdev, PRAUC_dev, AUPRC_dev, precision_dev, recall_dev, acc_dev = tester.test(validloader, device)
        AUC_test, AUC_clstest, PRAUC1, _, precision_test, recall_test, ACC = tester.test(testloader, device)
        AUCs = [epoch, time, loss_train, AUC_dev, PRAUC_dev,precision_dev,recall_dev,acc_dev]

        if AUC_dev > max_AUC_dev:
            tester.save_model(model, file_model)
            max_AUC_dev = AUC_dev
            epoch_label = epoch

        end = timeit.default_timer()
        time = end - start
        tester.save_AUCs(AUCs, file_AUCs)
        print('\t'.join(map(str, AUCs)))

    model.load_state_dict(torch.load(file_model))
    AUC_test, AUC_clstest, PRAUC1, _, precision_test, recall_test, ACC = tester.test(testloader, device)
    f1_score = 2 * precision_test * recall_test / (precision_test + recall_test + 1e-5)

    results = (
        'Best Epoch\tAUC_test\tPRAUC\tAccuracy\tPrecision_test\tRecall_test\tF1')
    metric = [epoch_label, AUC_test, PRAUC1, ACC, precision_test, recall_test, f1_score]

    with open(file_AUCs, 'a') as f:
        f.write(results + '\n')
        f.write('\t'.join(map(str, metric)) + '\n')

    print("The best model is epoch", epoch_label)