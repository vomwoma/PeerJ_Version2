"""
Evaluation script for English-Swahili NMT
Computes BLEU and chrF scores
"""

import argparse
import json
from pathlib import Path
from typing import List, Dict
import torch
from torch.utils.data import DataLoader
from sentencepiece import SentencePieceProcessor
import sacrebleu
from sacrebleu.metrics import BLEU, CHRF
from tqdm import tqdm

from model import Transformer
from dataset import TranslationDataset, collate_fn

# def evaluate_model(
#     model: Transformer,
#     dataloader: DataLoader,
#     device: torch.device,
#     src_tokenizer,
#     tgt_tokenizer,
#     max_gen_len: int = 100,
#     beam_size: int = 1
# ) -> Dict[str, float]:
def evaluate_model(
    model,
    dataloader,
    device,
    src_tokenizer,
    tgt_tokenizer,
    max_gen_len=100,
    include_comet: bool = True,
) -> Dict[str, float]:
    """Evaluate model and return metrics"""
    model.eval()
    
    all_sources = []
    all_generated = []
    all_references = []
    
    bleu_metric = BLEU()
    chrf_metric = CHRF()
    #meteor_metric = METEOR()

    comet_model = None
    if include_comet:
        from comet import download_model, load_from_checkpoint

        comet_model_path = download_model("Unbabel/wmt22-comet-da")
        comet_model = load_from_checkpoint(comet_model_path)
        comet_model.eval()

    with torch.no_grad():
        for src, tgt in tqdm(dataloader, desc='Evaluating'):
            src = src.to(device)
            tgt = tgt.to(device)
            
            # Generate translations
            # generated = model.generate(
            #     src,
            #     max_len=max_gen_len,
            #     start_token=1,  # BOS
            #     end_token=2,     # EOS
            #     beam_size=beam_size
            # )
            generated = model.generate(
            src,
            max_len=max_gen_len)
            
            # Decode
            for i in range(src.size(0)):
                gen_ids = generated[i].cpu().numpy().tolist()
                ref_ids = tgt[i, 1:].cpu().numpy().tolist()  # Skip BOS
                
                # Remove padding and EOS
                gen_ids = [t for t in gen_ids if t != 0 and t != 2]
                ref_ids = [t for t in ref_ids if t != 0 and t != 2]
                
                try:
                    gen_text = tgt_tokenizer.decode(gen_ids)
                    ref_text = tgt_tokenizer.decode(ref_ids)
                    

                    src_ids = src[i].cpu().numpy().tolist()
                    src_ids = [t for t in src_ids if t != 0 and t != 2]
                    
                    src_text = src_tokenizer.decode(src_ids)
                    
                    all_sources.append(src_text)
                    all_generated.append(gen_text)
                    all_references.append(ref_text)
                    # all_generated.append(gen_text)
                    # all_references.append([ref_text])
                except:
                    # Skip invalid sequences
                    continue
    
    # Compute BLEU and chrF
    if len(all_generated) > 0:
      bleu_score = bleu_metric.corpus_score(
        all_generated, [[r] for r in all_references]
    ).score
      chrf_score = chrf_metric.corpus_score(
        all_generated, [[r] for r in all_references]
    ).score

      comet_data = [
        {
            "src": src,
            "mt": hyp,
            "ref": ref
        }
        for src, hyp, ref in zip(all_sources, all_generated, all_references)
    ]
    else:
      bleu_score = 0.0
      chrf_score = 0.0
      comet_data = []
    # if len(all_generated) > 0:
    #     # bleu_score = bleu_metric.corpus_score(all_generated, all_references).score
    #     # chrf_score = chrf_metric.corpus_score(all_generated, all_references).score
    #     bleu_score = bleu_metric.corpus_score(all_generated, [[r] for r in all_references]).score

    #     chrf_score = chrf_metric.corpus_score(all_generated, [[r] for r in all_references]).score
        
    #     #meteor_score = meteor_metric.corpus_score(all_generated, [[r] for r in all_references]).score
        
    # else:
    #     bleu_score = 0.0
    #     chrf_score = 0.0
    
    #     comet_data = [
    #     {
    #         "src": src,
    #         "mt": hyp,
    #         "ref": ref
    #     }
    #     for src, hyp, ref in zip(all_sources, all_generated, all_references)
    # ]
    if include_comet and comet_model is not None and len(comet_data) > 0:
      comet_output = comet_model.predict(
        comet_data,
        batch_size=8,
        gpus=1 if device.type == "cuda" else 0
      )
      comet_score = float(comet_output.system_score)
    else:
      comet_score = 0.0
    # comet_output = comet_model.predict(
    #     comet_data,
    #     batch_size=8,
    #     gpus=1 if device.type == "cuda" else 0
    # )
    
    # comet_score = float(comet_output.system_score)
    # # metrics = {
    #     'bleu': bleu_score,
    #     'chrf': chrf_score,
    #     'n_samples': len(all_generated)
    # }
    metrics = {
    "bleu": bleu_score,
    "chrf": chrf_score,
    #"meteor": meteor_score,
    "comet": comet_score,
    "n_samples": len(all_generated)
    }
    return metrics, all_generated, all_references


def main():
    parser = argparse.ArgumentParser(description='Evaluate English-Swahili NMT model')
    parser.add_argument('--data-dir', type=str, required=True, help='Data directory')
    parser.add_argument('--model-path', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--output-file', type=str, default=None, help='Output file for translations')
    parser.add_argument('--d-model', type=int, default=512, help='Model dimension')
    parser.add_argument('--n-heads', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--n-encoder-layers', type=int, default=6, help='Encoder layers')
    parser.add_argument('--n-decoder-layers', type=int, default=6, help='Decoder layers')
    parser.add_argument('--d-ff', type=int, default=2048, help='Feed-forward dimension')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--max-len', type=int, default=128, help='Max sequence length')
    parser.add_argument('--max-gen-len', type=int, default=100, help='Max generation length')
    parser.add_argument('--beam-size', type=int, default=1, help='Beam size')
    parser.add_argument('--split', type=str, default='test', choices=['dev', 'test'], help='Split to evaluate')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load metadata
    with open(Path(args.data_dir) / 'metadata.json', 'r') as f:
        metadata = json.load(f)
    
    # Load tokenizers
    src_tokenizer = SentencePieceProcessor()
    src_tokenizer.load(metadata['bpe_en_model'])
    
    tgt_tokenizer = SentencePieceProcessor()
    tgt_tokenizer.load(metadata['bpe_sw_model'])
    
    src_vocab_size = src_tokenizer.get_piece_size()
    tgt_vocab_size = tgt_tokenizer.get_piece_size()
    
    # Create dataset
    dataset = TranslationDataset(
        Path(args.data_dir) / f'{args.split}.en.bpe',
        Path(args.data_dir) / f'{args.split}.sw.bpe',
        src_tokenizer, tgt_tokenizer, args.max_len
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2
    )
    
    # Create model
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_layers=args.n_decoder_layers,
        d_ff=args.d_ff,
        dropout=args.dropout
    ).to(device)
    
    # Load checkpoint
    checkpoint = torch.load(args.model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    print(f"Loaded model from {args.model_path}")
    
    # Evaluate
    metrics, generated, references = evaluate_model(
        model,
        dataloader,
        device,
        src_tokenizer,
        tgt_tokenizer,
        max_gen_len=args.max_gen_len,
        include_comet=True,
    )
    
    print(f"\n{'='*60}")
    print(f"Evaluation Results ({args.split} set)")
    print(f"{'='*60}")
    print(f"BLEU: {metrics['bleu']:.2f}")
    print(f"chrF: {metrics['chrf']:.2f}")
    #print(f"METEOR:  {metrics['meteor']:.2f}")
    print(f"COMET:   {metrics['comet']:.4f}")
    print(f"Number of samples: {metrics['n_samples']}")
    print(f"{'='*60}")
    


    # Save translations if requested
    if args.output_file:
        with open(args.output_file, 'w', encoding='utf-8') as f:
            for gen, ref in zip(generated, references):
                f.write(f"REF: {ref[0]}\n")
                f.write(f"GEN: {gen}\n")
                f.write("\n")
        print(f"\nTranslations saved to {args.output_file}")


if __name__ == '__main__':
    main()

