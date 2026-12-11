import sys
import argparse
import os
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger
from torch.utils.data import DataLoader
from configs import from_args
from models import prep_model
from dataset import prep_dataset, collate_fn, collate_fn_variable
from finetuning_callbacks import UnfreezeEncoderOnPlateau
from pathlib import Path
from datetime import datetime
import logging 

"""
--command example--

nohup python pretrain.py --modality pretrain --dataset_root "/work/abelab5/k_fuji/CASA/data/Voices-AWS/wav2vec2/dataset_duration=3_overlap=0" --dataset_annotator "A2" --audio_feature_extractor "wavlm" --audio_pretrained_model_name 'microsoft/wavlm-large' --output_dir "/work/abelab5/k_fuji/CASA/exp/wavlm" > try_wavlm.log 2>&1 &

"""
"""
BooleanOptionalAction使用例
true時：--dataset_do_single_label
false時：--no-dataset_do_single_label

nohup python pretrain.py --modality pretrain --dataset_root "/work/abelab5/k_fuji/CASA/data/Voices-AWS/whisper" --dataset_annotator "A2" --audio_feature_extractor "whisper" --audio_pretrained_model_name "openai/whisper-medium" --output_dir "/work/abelab5/k_fuji/CASA/exp/train_extractor/whisper" --audio_learning_rate 1e-5 --batch_size 4 --max_epochs 50 > try_whisper_lr=1.0e-5.log 2>&1 &
"""

def parse_args():
    parser = argparse.ArgumentParser(description="Train a stuttering detection model")
    # dataset arguments
    parser.add_argument("--dataset_name", type=str, default="sep28k", choices=["sep28k", "as70"], help="データセット名を指定")
    parser.add_argument('--dataset_sampling_rate', type=int, default=16000, help='Sampling rate for audio')
    parser.add_argument('--dataset_symptom_names', type=str, nargs="+", default=['P', 'B', 'SR', 'ISR', 'MUR'])
    parser.add_argument('--dataset_do_speaker_adaptation', action=argparse.BooleanOptionalAction, default=False, help="この設定を有効にした場合,テストデータの各話者クリップからランダムに10%づつ取り出し学習データに加える")
    
    # audio model arguments
    parser.add_argument('--audio_feature_extractor', type=str, default='wavlm', choices=['wav2vec2', 'wavlm', 'whisper'], help="feture extractor name")
    parser.add_argument('--audio_pretrained_model_name', type=str, default='microsoft/wavlm-large', choices=['facebook/wav2vec2-base-960h', 'microsoft/wavlm-large', 'openai/whisper-medium'], help='Pretrained audio model name')
    
    # added argument
    parser.add_argument('--audio_learning_rate', type=float, default=1e-5, help='Learning rate for audio model')
    parser.add_argument('--audio_architecture', type=str, default="lstm_multihead", choices=["lstm_singlehead", "lstm_multihead", "ensamble_transformer", "ensamble_linear", "ensamble_lstm"], help="classifierに用いるアーキテクチャタイプを指定")
    parser.add_argument("--audio_fusion_extractor_output", type=str, default="hconv", choices=["last_layer", "hconv", "extractorのtransformer出力の統合方法"])

    # training arguments
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--num_workers', type=int, default=16, help='Number of workers for data loading')
    parser.add_argument('--max_epochs', type=int, default=60, help='Maximum number of epochs for training')
    parser.add_argument('--gradient_clip_val', type=float, default=1.0, help='Gradient clipping value')
    parser.add_argument('--modality', type=str, choices=['audio', 'video', 'multimodal', 'exp_audio', 'pretrain'], required=True, help='Modality to train on. if you use model contained exp dirctory, you chose "exp_audio".')
    parser.add_argument('--output_dir', type=str, default='output', help='Output directory for saving models and logs')

    return parser.parse_args()

def main(args):
    config = from_args(args)
    print(config)
    
    # pretrain用のスクリプトなので，それ以外のmodalityは受け付けない
    if config.modality != "pretrain":
        raise ValueError(f"対象外のmodalityです: {config.modality}")
    
    # Initialize logger
    logger = TensorBoardLogger(os.path.join(config.output_dir,"tb_logs"), name="{}-stuttering-detection".format(config.modality))
    logger.log_hyperparams(vars(config))

    # TensorBoardと同じversionディレクトリへ保存
    log_dir = Path(logger.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # ファイルを自動生成
    log_path = log_dir / f"train_{datetime.now():%Y%m%d_%H%M%S}.log"
    # 以降のprintやTracebackをファイルへ出力
    log_file = log_path.open("a", encoding="utf-8", buffering=1)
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
    
    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(config.output_dir, 'checkpoints'),
        filename='stuttering-{epoch:02d}-{val_f1:.2f}',
        monitor='val/f1',
        mode='max',
        save_top_k=1
    )

    checkpoint_loss = ModelCheckpoint(
        dirpath=os.path.join(config.output_dir, 'checkpoints'),
        filename='stuttering-{epoch:02d}-{val_loss:.2f}',
        monitor='val/loss',
        mode='min',
        save_top_k=1
    )
    
    early_stopping = EarlyStopping(
        monitor='val/f1',
        patience=10,
        mode='max'
    )
    
    train_dataset = prep_dataset(
        config.dataset_config,
        classification_task=config.audio_model_config.classification_task,
        split="train",
        modality=config.modality
    )
    if config.dataset_config.name == "as70":
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            collate_fn=collate_fn_variable
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            collate_fn=collate_fn_variable
        )
    
    val_dataset = prep_dataset(
        config.dataset_config,
        classification_task=config.audio_model_config.classification_task,
        split="val",
        modality=config.modality
    )
    if config.dataset_config.name == "as70":
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            collate_fn=collate_fn_variable
        )        
    else:
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            collate_fn=collate_fn
        )
    
    model = prep_model(config)
    
    # select trainer
    if config.train_encoder == True:
        print("training extractor")
        unfreeze_encoder = UnfreezeEncoderOnPlateau(
            patience=3,
            min_delta=1e-4)
        # Trainer
        trainer = pl.Trainer(
            max_epochs=config.max_epochs,
            accelerator="gpu",
            devices=1,
            logger=logger,
            callbacks=[unfreeze_encoder, checkpoint_callback, checkpoint_loss, early_stopping],
            gradient_clip_val=1.0
        )
    else:
        # Trainer
        trainer = pl.Trainer(
            max_epochs=config.max_epochs,
            accelerator="gpu",
            devices=1,
            logger=logger,
            callbacks=[checkpoint_callback, checkpoint_loss, early_stopping],
            gradient_clip_val=1.0
        )
        
    # Train and val
    trainer.fit(model, train_loader, val_loader)
    
    print("training is end.")
    
if __name__ == "__main__":
    args = parse_args()
    main(args)