import argparse
import os
import time
from typing import Tuple

import pandas as pd
import torch
import torch.nn as nn
from sklearn import metrics
from transformers import AutoTokenizer, T5EncoderModel

from llmprop_dataset import create_dataloaders
from llmprop_model import Predictor
from llmprop_utils import (
    generate_mofseq,
    time_format,
    z_denormalize,
    mm_denormalize,
    ls_denormalize,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned LLMProp checkpoint")
    parser.add_argument("--checkpoint", required=True, help="Path to the model checkpoint (.pt) to evaluate")
    parser.add_argument(
        "--property_name",
        default="FE_atom",
        help="Target property column contained in the dataset",
    )
    parser.add_argument(
        "--train_data_path",
        default=None,
        help="Path to the CSV file used to compute normalization statistics. Defaults to data/<property>/mofseq/train.csv",
    )
    parser.add_argument(
        "--test_data_path",
        default=None,
        help="Path to the CSV file containing the evaluation split. Defaults to data/<property>/mofseq/test.csv",
    )
    parser.add_argument("--input_type", default="mofseq", help="Input column that the checkpoint expects")
    parser.add_argument("--max_len", type=int, default=512, help="Maximum input token length")
    parser.add_argument("--inference_bs", type=int, default=512, help="Batch size during evaluation")
    parser.add_argument("--drop_rate", type=float, default=0.2, help="Dropout rate of the predictor head")
    parser.add_argument(
        "--normalizer",
        choices=["z_norm", "mm_norm", "ls_norm", "no_norm"],
        default="z_norm",
        help="Label normalization technique used during training",
    )
    parser.add_argument(
        "--pooling",
        choices=["cls", "mean"],
        default="cls",
        help="Pooling strategy that was used during training",
    )
    parser.add_argument(
        "--model_name",
        choices=["llmprop", "llmprop_finetune"],
        default="llmprop_finetune",
        help="Backbone variant used during training",
    )
    return parser.parse_args()


def _default_split_path(split: str, property_name: str, input_type: str) -> str:
    candidates = [
        os.path.join("data", property_name, input_type, f"{split}.csv"),
        os.path.join("data", property_name.lower(), input_type, f"{split}.csv"),
        os.path.join("data", property_name.upper(), input_type, f"{split}.csv"),
    ]

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate

    # Fall back to the conventional layout even if the file is missing so the
    # subsequent existence check can raise a helpful error message.
    return candidates[1]


def _prepare_dataframe(
    df: pd.DataFrame,
    tokenizer,
    input_type: str,
    max_length: int,
) -> pd.DataFrame:
    if input_type != "mofseq":
        raise ValueError(f"This evaluation script currently supports input_type='mofseq'. Received: {input_type}")
    df = generate_mofseq(df, tokenizer, input_type, max_length=max_length)
    df = df.dropna(subset=[input_type]).drop_duplicates(subset=[input_type]).reset_index(drop=True)
    return df


def _build_tokenizer(pooling: str):
    tokenizer = AutoTokenizer.from_pretrained("t5-small")
    if pooling == "cls":
        tokenizer.add_tokens(["[CLS]"])
    tokenizer.add_tokens(["<mofname>", "</mofname>", "<mofid>", "</mofid>"])
    return tokenizer


def _load_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device,
) -> None:
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict, strict=False)


def evaluate(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    mae_loss: nn.Module,
    train_labels_mean: torch.Tensor,
    train_labels_std: torch.Tensor,
    train_labels_min: torch.Tensor,
    train_labels_max: torch.Tensor,
    normalizer: str = "z_norm",
) -> Tuple[float, float, list, list]:
    model.eval()
    predictions, targets = [], []

    with torch.no_grad():
        for batch in dataloader:
            batch_inputs, batch_masks, batch_labels = tuple(t.to(device) for t in batch)
            _, preds = model(batch_inputs, batch_masks)

            if normalizer == "z_norm":
                preds = z_denormalize(preds, train_labels_mean, train_labels_std)
            elif normalizer == "mm_norm":
                preds = mm_denormalize(preds, train_labels_min, train_labels_max)
            elif normalizer == "ls_norm":
                preds = ls_denormalize(preds)
            elif normalizer == "no_norm":
                pass

            predictions.extend(preds.squeeze(-1).cpu().tolist())
            targets.extend(batch_labels.squeeze(-1).cpu().tolist())

    predictions_tensor = torch.tensor(predictions)
    targets_tensor = torch.tensor(targets)
    mae = mae_loss(predictions_tensor, targets_tensor)
    r2 = metrics.r2_score(targets, predictions)
    return mae.item(), r2, predictions, targets


def main():
    args = parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    train_path = args.train_data_path or _default_split_path("train", args.property_name, args.input_type)
    test_path = args.test_data_path or _default_split_path("test", args.property_name, args.input_type)

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training data not found at {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test data not found at {test_path}")

    print(f"Loading training data from {train_path}")
    train_df = pd.read_csv(train_path)
    print(f"Loading test data from {test_path}")
    test_df = pd.read_csv(test_path)

    tokenizer = _build_tokenizer(args.pooling)

    train_df_prepared = _prepare_dataframe(train_df, tokenizer, args.input_type, args.max_len)
    test_df_prepared = _prepare_dataframe(test_df, tokenizer, args.input_type, args.max_len)

    train_labels = torch.tensor(train_df_prepared[args.property_name].to_numpy(), dtype=torch.float32)
    train_labels_mean = train_labels.mean()
    train_labels_std = train_labels.std()
    train_labels_min = train_labels.min()
    train_labels_max = train_labels.max()

    dataloader = create_dataloaders(
        tokenizer,
        test_df_prepared,
        args.max_len,
        args.inference_bs,
        property_value=args.property_name,
        pooling=args.pooling,
        normalize=False,
        input_type=args.input_type,
    )

    base_model = T5EncoderModel.from_pretrained("google/t5-v1_1-small")
    base_model.resize_token_embeddings(len(tokenizer))
    predictor = Predictor(base_model, 512, drop_rate=args.drop_rate, pooling=args.pooling, model_name=args.model_name)
    predictor.to(device)

    _load_checkpoint(predictor, args.checkpoint, device)

    mae_loss = nn.L1Loss()

    print("Starting evaluation...")
    start_time = time.time()
    mae, r2, preds, targets = evaluate(
        predictor,
        dataloader,
        device,
        mae_loss,
        train_labels_mean,
        train_labels_std,
        train_labels_min,
        train_labels_max,
        normalizer=args.normalizer,
    )
    elapsed = time_format(time.time() - start_time)

    print(f"MAE: {mae:.6f}")
    print(f"R2: {r2:.6f}")
    print(f"Evaluation finished in {elapsed}")

    results_df = test_df_prepared.copy()
    results_df["prediction"] = preds
    results_df["target"] = targets
    output_path = os.path.join(
        os.path.dirname(args.checkpoint),
        f"evaluation_{args.property_name.lower()}_predictions.csv",
    )
    results_df[["prediction", "target"]].to_csv(output_path, index=False)
    print(f"Saved predictions to {output_path}")


if __name__ == "__main__":
    main()
