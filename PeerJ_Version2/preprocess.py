"""
Data Preprocessing Pipeline for English-Swahili NMT
Includes Morfessor segmentation and BPE encoding
"""

import os
import argparse
import subprocess
from pathlib import Path
from typing import Tuple, List
import morfessor
from sentencepiece import SentencePieceProcessor, SentencePieceTrainer
import json
import pickle
# class MorfessorSegmenter:
#     """Wrapper for Morfessor morphological segmentation"""
    
#     def __init__(self, model_path: str = None):
#         self.model_path = model_path
#         self.model = None
        
#     def train(self, corpus_path: str, output_path: str):
#         """
#         Train Morfessor model on corpus
#         Args:
#             corpus_path: Path to text file (one sentence per line)
#             output_path: Path to save trained model
#         """
#         print(f"Training Morfessor model on {corpus_path}...")
        
#         # Read corpus and collect words with frequencies
#         word_counts = {}
#         with open(corpus_path, 'r', encoding='utf-8') as f:
#             for line in f:
#                 line = line.strip()
#                 if line:
#                     words = line.split()
#                     for word in words:
#                         word = word.strip()
#                         if word:
#                             word_counts[word] = word_counts.get(word, 0) + 1
        
#         # Prepare data in format expected by Morfessor: list of (count, atoms) tuples
#         # where atoms is a tuple of characters (must be hashable)
#         data = []
#         for word, count in word_counts.items():
#             # Convert word to tuple of characters (atoms) - must be tuple for hashing
#             atoms = tuple(word)
#             data.append((count, atoms))
        
#         # Train Morfessor baseline model
#         model = morfessor.BaselineModel()
        
#         # Load data in the correct format: list of (count, atoms) tuples
#         model.load_data(data)
        
#         # Train model
#         model.train_batch()
        
#         # Save model
#         model.write_binary_model(output_path)
#         self.model = model
#         self.model_path = output_path
#         print(f"Morfessor model saved to {output_path}")
        
#     def load(self, model_path: str):
#         """Load pre-trained Morfessor model"""
#         model = morfessor.BaselineModel()
#         model.read_binary_model(model_path)
#         self.model = model
#         self.model_path = model_path
        
#     def segment(self, text: str) -> str:
#         """
#         Segment text using Morfessor
#         Args:
#             text: Input text (sentence)
#         Returns:
#             Segmented text with morphemes separated by spaces
#         """
#         if self.model is None:
#             raise ValueError("Model not loaded. Call load() or train() first.")
        
#         words = text.split()
#         segmented_words = []
        
#         for word in words:
#             # Get segmentation
#             segments = self.model.viterbi_segment(word)[0]
#             # Join segments with spaces
#             segmented_word = ' '.join(segments)
#             segmented_words.append(segmented_word)
        
#         return ' '.join(segmented_words)
    
#     def segment_file(self, input_path: str, output_path: str):
#         """Segment entire file"""
#         print(f"Segmenting {input_path}...")
#         with open(input_path, 'r', encoding='utf-8') as f_in, \
#              open(output_path, 'w', encoding='utf-8') as f_out:
#             for line in f_in:
#                 line = line.strip()
#                 if line:
#                     segmented = self.segment(line)
#                     f_out.write(segmented + '\n')
#                 else:
#                     f_out.write('\n')
#         print(f"Segmented text saved to {output_path}")

class MorfessorSegmenter:
    """Wrapper for Morfessor morphological segmentation"""

    def __init__(self, model_path: str = None):
        self.model_path = model_path
        self.model = None

    def train(self, corpus_path: str, output_path: str):
        print(f"Training Morfessor model on {corpus_path}...")

        word_counts = {}
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                for word in line.strip().split():
                    word_counts[word] = word_counts.get(word, 0) + 1

        # Morfessor expects: (count, tuple(characters))
        data = [(count, tuple(word)) for word, count in word_counts.items()]

        model = morfessor.BaselineModel()
        model.load_data(data)
        model.train_batch()

        # ✅ universal save
        with open(output_path, "wb") as f:
            pickle.dump(model, f)

        self.model = model
        self.model_path = output_path
        print(f"Morfessor model saved to {output_path}")

    def load(self, model_path: str):
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        self.model_path = model_path

    def segment(self, text: str) -> str:
        if self.model is None:
            raise ValueError("Model not loaded.")

        segmented_words = []
        for word in text.split():
            segments, _ = self.model.viterbi_segment(word)
            segmented_words.append(" ".join(segments))

        return " ".join(segmented_words)

    def segment_file(self, input_path: str, output_path: str):
        print(f"Segmenting {input_path}...")
        with open(input_path, "r", encoding="utf-8") as f_in, \
             open(output_path, "w", encoding="utf-8") as f_out:
            for line in f_in:
                line = line.strip()
                f_out.write(self.segment(line) + "\n" if line else "\n")


class BPETokenizer:
    """BPE tokenizer using SentencePiece"""
    
    def __init__(self, model_path: str = None):
        self.model_path = model_path
        self.sp = None
        
    def train(self, corpus_path: str, output_path: str, vocab_size: int = 32000, 
              model_type: str = 'bpe'):
        """
        Train BPE model
        Args:
            corpus_path: Path to text file (one sentence per line)
            output_path: Path prefix for saving model (will add .model)
            vocab_size: Vocabulary size
            model_type: 'bpe' or 'unigram'
        """
        print(f"Training BPE model on {corpus_path}...")
        
        SentencePieceTrainer.train(
            input=corpus_path,
            model_prefix=output_path,
            vocab_size=vocab_size,
            model_type=model_type,
            character_coverage=0.9995,
            num_threads=4
        )
        
        self.model_path = output_path + '.model'
        self.load(self.model_path)
        print(f"BPE model saved to {self.model_path}")
        
    def load(self, model_path: str):
        """Load pre-trained BPE model"""
        self.sp = SentencePieceProcessor()
        self.sp.load(model_path)
        self.model_path = model_path
        
    def encode(self, text: str, out_type: str = 'str') -> List[int]:
        """
        Encode text to token IDs
        Args:
            text: Input text
            out_type: 'str' for string tokens, 'int' for token IDs
        Returns:
            List of tokens or token IDs
        """
        if self.sp is None:
            raise ValueError("Model not loaded. Call load() or train() first.")
        
        if out_type == 'int':
            return self.sp.encode_as_ids(text)
        else:
            return self.sp.encode_as_pieces(text)
    
    def decode(self, tokens) -> str:
        """Decode tokens to text"""
        if self.sp is None:
            raise ValueError("Model not loaded. Call load() or train() first.")
        
        if isinstance(tokens[0], int):
            return self.sp.decode_ids(tokens)
        else:
            return self.sp.decode_pieces(tokens)
    
    def encode_file(self, input_path: str, output_path: str, out_type: str = 'str'):
        """Encode entire file"""
        print(f"Encoding {input_path}...")
        with open(input_path, 'r', encoding='utf-8') as f_in, \
             open(output_path, 'w', encoding='utf-8') as f_out:
            for line in f_in:
                line = line.strip()
                if line:
                    tokens = self.encode(line, out_type=out_type)
                    if out_type == 'int':
                        f_out.write(' '.join(map(str, tokens)) + '\n')
                    else:
                        f_out.write(' '.join(tokens) + '\n')
                else:
                    f_out.write('\n')
        print(f"Encoded text saved to {output_path}")


def prepare_data(
    src_file: str,
    tgt_file: str,
    output_dir: str,
    train_split: float = 0.9,
    dev_split: float = 0.05,
    use_morfessor: bool = True,
    bpe_vocab_size: int = 16000
    #bpe_vocab_size: int = 32000
):
    """
    Complete data preprocessing pipeline
    Args:
        src_file: Source language file (English)
        tgt_file: Target language file (Swahili)
        output_dir: Output directory for processed data
        train_split: Proportion of data for training
        dev_split: Proportion of data for dev (rest goes to test)
        use_morfessor: Whether to use Morfessor on target side
        bpe_vocab_size: BPE vocabulary size
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Data Preprocessing Pipeline")
    print("=" * 60)
    
    # Step 1: Split data into train/dev/test
    print("\n[1/5] Splitting data into train/dev/test...")
    with open(src_file, 'r', encoding='utf-8') as f_src, \
         open(tgt_file, 'r', encoding='utf-8') as f_tgt:
        src_lines = [line.strip() for line in f_src if line.strip()]
        tgt_lines = [line.strip() for line in f_tgt if line.strip()]
    
    assert len(src_lines) == len(tgt_lines), "Source and target files must have same number of lines"
    
    n_total = len(src_lines)
    n_train = int(n_total * train_split)
    n_dev = int(n_total * dev_split)
    
    # Split data
    train_src = src_lines[:n_train]
    train_tgt = tgt_lines[:n_train]
    dev_src = src_lines[n_train:n_train+n_dev]
    dev_tgt = tgt_lines[n_train:n_train+n_dev]
    test_src = src_lines[n_train+n_dev:]
    test_tgt = tgt_lines[n_train+n_dev:]
    
    print(f"Train: {len(train_src)} pairs")
    print(f"Dev: {len(dev_src)} pairs")
    print(f"Test: {len(test_tgt)} pairs")
    
    # Save raw splits
    for split_name, src_data, tgt_data in [
        ('train', train_src, train_tgt),
        ('dev', dev_src, dev_tgt),
        ('test', test_src, test_tgt)
    ]:
        with open(output_dir / f'{split_name}.en', 'w', encoding='utf-8') as f:
            f.write('\n'.join(src_data) + '\n')
        with open(output_dir / f'{split_name}.sw', 'w', encoding='utf-8') as f:
            f.write('\n'.join(tgt_data) + '\n')
    
    # Step 2: Apply Morfessor to Swahili (target side)
    morfessor_model_path = None
    if use_morfessor:
        print("\n[2/5] Training Morfessor on Swahili training data...")
        morfessor_model_path = output_dir / "morfessor_sw.model"
        morfessor_seg = MorfessorSegmenter()
        morfessor_seg.train(
            corpus_path=str(output_dir / 'train.sw'),
            output_path=str(morfessor_model_path)
        )
        
        print("\n[3/5] Applying Morfessor segmentation...")
        for split in ['train', 'dev', 'test']:
            morfessor_seg.segment_file(
                input_path=str(output_dir / f'{split}.sw'),
                output_path=str(output_dir / f'{split}.sw.morf')
            )
        tgt_suffix = '.sw.morf'
    else:
        tgt_suffix = '.sw'
    
    # Step 3: Train BPE models
    print("\n[4/5] Training BPE models...")
    
    # English BPE
    en_bpe = BPETokenizer()
    en_bpe.train(
        corpus_path=str(output_dir / 'train.en'),
        output_path=str(output_dir / 'bpe.en'),
        vocab_size=bpe_vocab_size
    )
    
    # Swahili BPE (on Morfessor-segmented text if used)
    sw_bpe = BPETokenizer()
    sw_bpe.train(
        corpus_path=str(output_dir / f'train{tgt_suffix}'),
        output_path=str(output_dir / 'bpe.sw'),
        vocab_size=bpe_vocab_size
    )
    
    # Step 4: Apply BPE encoding
    print("\n[5/5] Applying BPE encoding...")
    for split in ['train', 'dev', 'test']:
        en_bpe.encode_file(
            input_path=str(output_dir / f'{split}.en'),
            output_path=str(output_dir / f'{split}.en.bpe'),
            out_type='str'
        )
        sw_bpe.encode_file(
            input_path=str(output_dir / f'{split}{tgt_suffix}'),
            output_path=str(output_dir / f'{split}.sw.bpe'),
            out_type='str'
        )
    
    # Save metadata
    metadata = {
        'n_train': len(train_src),
        'n_dev': len(dev_src),
        'n_test': len(test_src),
        'use_morfessor': use_morfessor,
        'bpe_vocab_size': bpe_vocab_size,
        'morfessor_model': str(morfessor_model_path) if use_morfessor else None,
        'bpe_en_model': str(output_dir / 'bpe.en.model'),
        'bpe_sw_model': str(output_dir / 'bpe.sw.model')
    }
    
    with open(output_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("\n" + "=" * 60)
    print("Preprocessing complete!")
    print(f"Processed data saved to: {output_dir}")
    print("=" * 60)
    
    return output_dir


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Preprocess English-Swahili parallel data')
    parser.add_argument('--src', type=str, required=True, help='Source language file (English)')
    parser.add_argument('--tgt', type=str, required=True, help='Target language file (Swahili)')
    parser.add_argument('--output', type=str, required=True, help='Output directory')
    parser.add_argument('--train-split', type=float, default=0.9, help='Training split ratio')
    parser.add_argument('--dev-split', type=float, default=0.05, help='Dev split ratio')
    parser.add_argument('--no-morfessor', action='store_true', help='Skip Morfessor segmentation')
    parser.add_argument('--bpe-vocab-size', type=int, default=32000, help='BPE vocabulary size')
    
    args = parser.parse_args()
    
    prepare_data(
        src_file=args.src,
        tgt_file=args.tgt,
        output_dir=args.output,
        train_split=args.train_split,
        dev_split=args.dev_split,
        use_morfessor=not args.no_morfessor,
        bpe_vocab_size=args.bpe_vocab_size
    )

