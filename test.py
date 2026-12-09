"""
学習は行わず，検証，テストだけ行うスクリプト
median filterのk値とthresholdは検証1epoch分で決定
マルチラベル分類タスクのみに対応
"""

import os
import sys
import argparse
import torch
import csv
import logging
from datetime import datetime
from pathlib import Path
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from configs import AudioModelConfig, DatasetConfig
from dataset import FrameLevelAudioDataset, collate_fn
from models import FrameLevelAudioClassificationModule
from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger
import json

class ValidationCalibratedModule(FrameLevelAudioClassificationModule):
    def on_load_checkpoint(self, checkpoint):
        # 親クラスが要求する設定値を仮置きする。
        # 検証後に、検証セットから求めた値で上書きされる。
        # on_load_checkpoint実行時に，best_thresholdsとmedian_kが定義されていない場合は，仮置きする必要がある．
        # checkpoint = dict(checkpoint)
        # checkpoint["best_thresholds"] = [0.5] * len(self.label_names)
        # checkpoint["median_k"] = {
        #     name: 1 for name in self.label_names
        # }
        # super().on_load_checkpoint(checkpoint)
        pass

    # 以下は混同行列を作成するスクリプト
    def on_test_epoch_start(self):
        super().on_test_epoch_start()

        self.test_conf.reset()
        self._reset_event_metrics("test")

        # anyは症状をまとめたラベルなので、症状間の誤り集計から除外する
        self.confusion_names = [
            name for name in self.label_names if name != "any"
        ]
        self.confusion_indices = [
            self.label_names.index(name)
            for name in self.confusion_names
        ]

        num_symptoms = len(self.confusion_names)

        self.symptom_errors = torch.zeros(
            num_symptoms,
            num_symptoms,
            dtype=torch.int64,
        )

    def test_step(self, batch, batch_idx):
        # 既存の指標・event評価をそのまま実行する
        outputs = super().test_step(batch, batch_idx)

        # 閾値処理・平滑化後の予測を使用
        preds = outputs["preds"].detach().bool()
        labels = outputs["labels"].detach().bool()

        # (B, T, C) → (B*T, 症状数)
        preds = preds.reshape(-1, len(self.label_names))
        labels = labels.reshape(-1, len(self.label_names))

        preds = preds[:, self.confusion_indices]
        labels = labels[:, self.confusion_indices]

        # 正解は1だが予測は0：見逃した症状
        missed = labels & ~preds

        # 正解は0だが予測は1：誤って予測した症状
        false_positive = ~labels & preds
        
        missed_cpu = missed.to(device="cpu", dtype=torch.int64)
        false_positive_cpu = false_positive.to(device="cpu", dtype=torch.int64)

        # 行：見逃した症状
        # 列：同じフレームで誤って予測した症状
        counts = missed_cpu.T @ false_positive_cpu
        self.symptom_errors += counts

        return outputs

    def on_test_epoch_end(self):
        # 既存のF1・event指標・TP/FP/FN/TNの出力
        super().on_test_epoch_end()

        output_dir = Path(self.confusion_output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. 全ラベルのTP・FP・FN・TNを保存
        cm = self.test_conf.compute().detach().cpu()

        class_metrics_path = output_dir / "per_class_confusion.csv"

        with class_metrics_path.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.writer(file)
            writer.writerow(["label", "TP", "FP", "FN", "TN"])

            for index, name in enumerate(self.label_names):
                writer.writerow([
                    name,
                    int(cm[index, 1, 1].item()),
                    int(cm[index, 0, 1].item()),
                    int(cm[index, 1, 0].item()),
                    int(cm[index, 0, 0].item()),
                ])

        # 2. 症状間の誤りの組み合わせを保存
        symptom_errors_path = output_dir / "symptom_errors.csv"

        with symptom_errors_path.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.writer(file)
            writer.writerow([
                "missed_true_label / false_positive_label",
                *self.confusion_names,
            ])

            for index, name in enumerate(self.confusion_names):
                writer.writerow([
                    name,
                    *self.symptom_errors[index].tolist(),
                ])

        print("\n症状間の誤り：行=見逃した症状、列=誤検出した症状")

        if self.confusion_names:
            print(
                f"{'':>8}"
                + "".join(
                    f"{name:>10}" for name in self.confusion_names
                )
            )

            for index, name in enumerate(self.confusion_names):
                print(
                    f"{name:>8}"
                    + "".join(
                        f"{count:>10}"
                        for count in self.symptom_errors[index].tolist()
                    )
                )

        print(f"\nSaved: {class_metrics_path}")
        print(f"Saved: {symptom_errors_path}")

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    # dataset config
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to a checkpoint written by pretrain.py")
    parser.add_argument('--dataset_root', type=Path, default='/work/abelab5/k_fuji/CASA/data/Voices-AWS/wav2vec2/dataset_duration=3_overlap=0', help='Root directory for dataset')
    parser.add_argument("--dataset_annotator", default="A2", help="Label CSV basename (the test rows in A2.csv are Gold)")
    # audio config
    parser.add_argument("--audio_feature_extractor", choices=["wav2vec2", "wavlm", "whisper"], default="wavlm")
    parser.add_argument('--audio_pretrained_model_name', type=str, default='microsoft/wavlm-large', choices=['facebook/wav2vec2-base-960h', 'microsoft/wavlm-large', 'openai/whisper-medium'], help='Pretrained audio model name')
    parser.add_argument("--audio_architecture", choices=["lstm_singlehead", "lstm_multihead"], default="lstm_multihead")
    parser.add_argument("--audio_fusion_extractor_output", choices=["last_layer", "hconv"], default="hconv")
    parser.add_argument("--audio_iou_threshold", type=float, default=0.5)
    parser.add_argument("--audio_classifier_output_dim", type=int, default=6, choices=[6, 5, 1], help="分類器から出力されるクラス数を決定：吃音ありなしは1, 5症状のみの分類は5, 5症状+anyは6を指定")
    # other config
    parser.add_argument('--output_dir', type=str, default='output', help='Output directory for saving models and logs')
    parser.add_argument('--modality', type=str, choices=['audio', 'video', 'multimodal', 'exp_audio', 'finetune'], required=True, help='Modality to train on. if you use model contained exp dirctory, you chose "exp_audio".')
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--accelerator", choices=["auto", "gpu", "cpu"], default="gpu")
    
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    labels = args.dataset_root / "labels" / f"{args.dataset_annotator}.csv"
    if not labels.is_file():
        parser.error(f"label file not found: {labels}")
    return args

def main(args):
    logger = TensorBoardLogger(os.path.join(args.output_dir, 'tb_logs'), name="{}-stuttering-detection".format(args.modality))
    
    # TensorBoardと同じversionディレクトリへ保存
    log_dir = Path(logger.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # ファイルを自動生成
    log_path = log_dir / f"test_{datetime.now():%Y%m%d_%H%M%S}.log"
    log_file = log_path.open("a", encoding="utf-8", buffering=1)
    # 以降のprintやTracebackをファイルへ出力
    sys.stdout = log_file
    sys.stderr = log_file
    
    # Lightningの既存ハンドラも同じファイルへ切り替える
    lightning_logger = logging.getLogger("pytorch_lightning")

    for handler in lightning_logger.handlers:
        if (
            isinstance(handler, logging.StreamHandler)
            and not isinstance(handler, logging.FileHandler)
        ):
            handler.setStream(log_file)

    if args.audio_classifier_output_dim == 6:
        labels_names = ['P', 'B', 'SR', 'ISR','MUR', 'any']
    elif args.audio_classifier_output_dim == 5:
        labels_names = ['P', 'B', 'SR', 'ISR','MUR']
    elif args.audio_classifier_output_dim == 1:
        labels_names = ['any']
    else: raise ValueError(f"unexpected output dim.")
    
    model_config = AudioModelConfig(
        feature_extractor=args.audio_feature_extractor,
        pretrained_model_name=args.audio_pretrained_model_name,
        architecture=args.audio_architecture,
        fusion_extractor_output=args.audio_fusion_extractor_output,
        classification_task="multilabel",
        label_names=labels_names,
        num_labels=len(labels_names),
        classifier_output_dim=args.audio_classifier_output_dim,
        iou_threshold=args.audio_iou_threshold,
    )

    def make_loader(split):
        dataset = FrameLevelAudioDataset(
        root=str(args.dataset_root),
        annotator=args.dataset_annotator,
        symptom_names=DatasetConfig.symptom_names,
        classification_task=model_config.classification_task,
        split=split,
        feature_extractor=model_config.feature_extractor,
        pretrained_model_name=model_config.pretrained_model_name,
        )

        if len(dataset) == 0:
                raise ValueError(f"No test clips found in {args.dataset_annotator}.csv")
    
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
        )
        return loader

    val_loader = make_loader("val")
    test_loader = make_loader("test")
    
    model = ValidationCalibratedModule.load_from_checkpoint(args.checkpoint,
                                                            config=model_config,
                                                            map_location="cpu",
                                                            strict=True,
                                                            )
    trainer = pl.Trainer(devices=1, logger=logger, enable_checkpointing=False)
    model.confusion_output_dir = log_dir

    # 重みを更新せず，val全体から閾値・平滑化窓を選ぶ
    # 既存のon_validation_epoch_endが呼び出される
    trainer.validate(model, dataloaders=val_loader)
    calibration = {
        "checkpoint": str(args.checkpoint),
        "split": "val",
        "label_names": model.label_names,
        "best_threshold": [float(value) for value in model.best_thresholds],
        "median_k": {name: int(value) for name, value in model.window_dict.items()},
    }
    
    # ログの保存
    calibration_path = log_dir / "calibration.json"
    calibration_path.write_text(
        json.dumps(calibration, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(calibration, ensure_ascii=False, indent=2))
    print(f"Saved calibration: {calibration_path}")
    # 同じモデルに保持された設定でtestを評価する.
    return trainer.test(model, dataloaders=test_loader)



if __name__ == "__main__":
    main(parse_args())
