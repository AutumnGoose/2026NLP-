# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
#
from collections import OrderedDict
import json
import transformers
import argparse
transformers.logging.set_verbosity(transformers.logging.ERROR)
import time
import torch
from src.token_dataset import  tokenize_and_align_labels
from src.utils import  print_args, setup_seed
from src.models import get_model
import os
from datasets import load_dataset

# 导入 seqeval 库
try:
    from seqeval.metrics import classification_report, f1_score, precision_score, recall_score, accuracy_score
    SEQEVAL_AVAILABLE = True
except ImportError:
    print("Warning: seqeval library not installed. Using simple evaluation.")
    SEQEVAL_AVAILABLE = False
    from collections import defaultdict

def get_labels(labels_list):
    all_labels=set()
    for labels in labels_list:
        all_labels=all_labels | set(labels)
    all_labels=list(all_labels)
    all_labels.sort()
    return all_labels

def evaluate_f1(id_to_label, labels_list, predictions):
    true_predictions=[]
    true_labels_list=[]
    assert len(predictions)==len(labels_list)
    
    # 将ID转换为标签名称
    for prediction, labels in zip(predictions, labels_list):
        assert len(prediction)==len(labels)
        true_prediction=[]
        true_labels=[]
        for i, label in enumerate(labels):
            if label!=-100:
                true_labels.append(id_to_label[label])
                true_prediction.append(id_to_label[prediction[i]])
        true_predictions.append(true_prediction)
        true_labels_list.append(true_labels)

    if SEQEVAL_AVAILABLE:
        # 使用 seqeval 库计算指标
        report = classification_report(true_labels_list, true_predictions, output_dict=True)
        
        # 计算总体指标
        overall_f1 = f1_score(true_labels_list, true_predictions)
        overall_precision = precision_score(true_labels_list, true_predictions)
        overall_recall = recall_score(true_labels_list, true_predictions)
        overall_accuracy = accuracy_score(true_labels_list, true_predictions)
        
        results = {
            "overall_precision": overall_precision,
            "overall_recall": overall_recall,
            "overall_f1": overall_f1,
            "overall_accuracy": overall_accuracy,
            "report": report
        }
    else:
        # 简单的评估函数，当seqeval不可用时
        print("Warning: Using simple evaluation because seqeval is not available.")
        results = simple_evaluate_f1(true_labels_list, true_predictions)
    
    return results

def simple_evaluate_f1(true_labels_list, true_predictions):
    """
    当seqeval库不可用时的简单评估函数
    """
    # 展平所有标签和预测
    all_true_labels = []
    all_pred_labels = []
    
    for true_labels, pred_labels in zip(true_labels_list, true_predictions):
        all_true_labels.extend(true_labels)
        all_pred_labels.extend(pred_labels)
    
    # 计算总体准确率
    correct = sum(1 for t, p in zip(all_true_labels, all_pred_labels) if t == p)
    total = len(all_true_labels)
    overall_accuracy = correct / total if total > 0 else 0
    
    # 收集所有实体类型
    entity_types = set()
    for label in all_true_labels:
        if label != 'O':
            entity_types.add(label[2:])  # 去掉B-或I-前缀
    
    # 计算每个实体类型的指标
    metrics_by_type = {}
    for entity_type in entity_types:
        tp = fp = fn = 0
        
        for true_label, pred_label in zip(all_true_labels, all_pred_labels):
            true_is_entity = true_label.endswith(entity_type)
            pred_is_entity = pred_label.endswith(entity_type)
            
            if true_is_entity and pred_is_entity:
                if true_label == pred_label:
                    tp += 1
                else:
                    fp += 1
            elif true_is_entity and not pred_is_entity:
                fn += 1
            elif not true_is_entity and pred_is_entity:
                fp += 1
        
        # 计算精确率、召回率和F1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics_by_type[entity_type] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": tp + fn
        }
    
    # 计算宏平均
    if metrics_by_type:
        macro_precision = sum(m["precision"] for m in metrics_by_type.values()) / len(metrics_by_type)
        macro_recall = sum(m["recall"] for m in metrics_by_type.values()) / len(metrics_by_type)
        macro_f1 = sum(m["f1"] for m in metrics_by_type.values()) / len(metrics_by_type)
        
        # 计算微平均
        total_tp = sum(1 for t, p in zip(all_true_labels, all_pred_labels) 
                      if t != 'O' and p != 'O' and t == p)
        total_fp = sum(1 for t, p in zip(all_true_labels, all_pred_labels) 
                      if p != 'O' and (t == 'O' or t != p))
        total_fn = sum(1 for t, p in zip(all_true_labels, all_pred_labels) 
                      if t != 'O' and (p == 'O' or t != p))
        
        micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall) if (micro_precision + micro_recall) > 0 else 0
    else:
        macro_precision = macro_recall = macro_f1 = 0
        micro_precision = micro_recall = micro_f1 = 0
    
    results = {
        "overall_precision": micro_precision,
        "overall_recall": micro_recall,
        "overall_f1": micro_f1,
        "overall_accuracy": overall_accuracy,
        "report": {
            "macro avg": {
                "precision": macro_precision,
                "recall": macro_recall,
                "f1": macro_f1
            },
            "micro avg": {
                "precision": micro_precision,
                "recall": micro_recall,
                "f1": micro_f1
            }
        }
    }
    
    return results

def main(args):
    setup_seed(777)
    
    # 设置设备为CPU
    device = torch.device("cpu")
    print(f"Using device: {device}")
    
    # 注释掉CUDA设置，使用CPU
    # os.environ["CUDA_VISIBLE_DEVICES"]="0"
    
    # load dataset
    data_files = {
        'adv': os.path.join('data', args.data_folder, f'adv_texts_{args.model}.json'),
    }
    eval_key='adv'
    datasets = load_dataset('json', data_files=data_files)
    
    # 加载标签映射
    label_to_id_file='label_to_id.json'
    with open(os.path.join('data', args.data_folder, label_to_id_file),'r', encoding='utf-8') as f:
        label_to_id = json.load(f)
    
    id_to_label = {id: label for label,id in label_to_id.items()}
    num_labels=len(label_to_id)
    
    # Load tokenizer, model
    tokenizer, model = get_model(args.model, num_labels, args.model_checkpoint_folder)
    
    # 将模型移动到设备
    model = model.to(device)
    
    ### get id input
    encoded_dataset = datasets.map(tokenize_and_align_labels, batched=True, fn_kwargs = {'tokenizer': tokenizer, 'label_to_id': label_to_id}, load_from_cache_file =False)
    total_example=len(encoded_dataset[eval_key]['tokens'])
    labels=encoded_dataset[eval_key]['labels']
    predictions=[]
    
    with torch.no_grad():
        model.eval()
        for i in range(0,total_example):
            input_ids=torch.tensor(encoded_dataset[eval_key]['input_ids'][i], device=device, dtype=torch.int64).unsqueeze(0)
            
            # 如果有attention_mask和token_type_ids，也加上
            attention_mask = None
            token_type_ids = None
            
            if 'attention_mask' in encoded_dataset[eval_key]:
                attention_mask = torch.tensor(encoded_dataset[eval_key]['attention_mask'][i], device=device, dtype=torch.int64).unsqueeze(0)
            
            if 'token_type_ids' in encoded_dataset[eval_key]:
                token_type_ids = torch.tensor(encoded_dataset[eval_key]['token_type_ids'][i], device=device, dtype=torch.int64).unsqueeze(0)
            
            # 根据可用的输入运行模型
            if attention_mask is not None and token_type_ids is not None:
                prediction = model(input_ids=input_ids, 
                                   attention_mask=attention_mask, 
                                   token_type_ids=token_type_ids).logits
            elif attention_mask is not None:
                prediction = model(input_ids=input_ids, 
                                   attention_mask=attention_mask).logits
            else:
                prediction = model(input_ids=input_ids).logits
            
            prediction=torch.argmax(prediction[0],dim=1).tolist()
            predictions.append(prediction)
    
    output_path=os.path.join('data', args.data_folder, f'result_{args.model}.json')
    results=evaluate_f1(id_to_label,labels,predictions)
    
    output_results= {
                "precision": results["overall_precision"],
                "recall": results["overall_recall"],
                "f1": results["overall_f1"],
                "accuracy": results["overall_accuracy"],
            }
    
    print("Evaluation Results:")
    print(f"Precision: {results['overall_precision']:.4f}")
    print(f"Recall: {results['overall_recall']:.4f}")
    print(f"F1 Score: {results['overall_f1']:.4f}")
    print(f"Accuracy: {results['overall_accuracy']:.4f}")
    
    # 如果有详细报告，也打印出来
    if 'report' in results and results['report']:
        print("\nDetailed Report:")
        if isinstance(results['report'], dict):
            for entity_type, metrics in results['report'].items():
                if entity_type not in ['macro avg', 'micro avg', 'weighted avg']:
                    print(f"{entity_type}: Precision={metrics.get('precision', 0):.4f}, "
                          f"Recall={metrics.get('recall', 0):.4f}, "
                          f"F1={metrics.get('f1-score', metrics.get('f1', 0)):.4f}, "
                          f"Support={metrics.get('support', 0)}")
    
    with open(output_path,'w', encoding='utf-8') as f:
        json.dump(output_results,f,indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluation")

    # save and load
    parser.add_argument("--output_name", default="", type=str,
                        help="specify name")
    parser.add_argument("--model_checkpoint_folder", default='logdir/atis-demo1/pytorch_model.bin', type=str,
                        help="folder for loading GPT2 model trained with BERT tokenizer")    
    parser.add_argument("--data_folder", type=str, default="atis_temp",
                        help="folder in which to store data")
    parser.add_argument("--model", default="bert-base-uncased", type=str,
                        help="type of model")
    parser.add_argument("--run_id", default=0, type=int,
                        help="run_id_for_save")
    args = parser.parse_args()
    print_args(args)
    start=time.time()
    main(args)
    print(f"Lasted time:{(time.time()-start)/60} min")