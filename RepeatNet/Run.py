# standard imports
from pathlib import Path
import argparse
import codecs
import numpy as np
import random
import sys

# PyTorch imports
from torch import optim
import torch.backends.cudnn as cudnn

# RepeatNet imports
REPEATNET_REPO_PATH = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(REPEATNET_REPO_PATH))
from Common.CumulativeTrainer import *
from RepeatNet.Dataset import *
from RepeatNet.Model import *

def get_ms():
    return time.time() * 1000

def init_seed(seed=None):
    if seed is None:
        seed = int(get_ms() // 1000)

    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

epoches=100
embedding_size=128
hidden_size=128
item_vocab_size=10+1


def train(args):
    batch_size = 1024

    train_dataset = RepeatNetDataset(args.data_path / 'demo.train')
    train_size=train_dataset.len

    model = RepeatNet(embedding_size, hidden_size, item_vocab_size)
    init_params(model)

    trainer = CumulativeTrainer(model, None, None, args.local_rank, 4)
    model_optimizer = optim.Adam(model.parameters())

    for i in range(epoches):
        trainer.train_epoch('train', train_dataset, collate_fn, batch_size, i, model_optimizer)
        trainer.serialize(i, output_path=args.output_path / 'model')

def infer(args):
    batch_size = 1024

    valid_dataset = RepeatNetDataset(args.data_path / 'demo.valid')
    test_dataset = RepeatNetDataset(args.data_path / 'demo.test')

    model_path = args.output_path / 'model'
    if not model_path.is_dir():
        raise ValueError(f"Model path not found: {model_path}\nRun 'train' mode first.")

    result_path = args.output_path / 'result'
    result_path.mkdir(exist_ok=True)

    for model_pkl in sorted(model_path.glob('*.pkl'), key=lambda x: int(x.stem)):
        i = int(model_pkl.stem)
        print('epoch', i)

        model = RepeatNet(embedding_size, hidden_size, item_vocab_size)
        model.load_state_dict(torch.load(model_pkl, map_location='cpu'))
        trainer = CumulativeTrainer(model, None, None, args.local_rank, 4)

        rs = trainer.predict('infer', valid_dataset, collate_fn, batch_size, i, args.output_path)
        file = codecs.open(result_path / f'{i}.valid', mode='w', encoding='utf-8')
        for data, output in rs:
            scores, index=output
            label=data['item_tgt']
            for j in range(label.size(0)):
                file.write('[' + ','.join([str(id) for id in index[j, :50].tolist()]) + ']|[' + ','.join([str(id) for id in label[j].tolist()]) + ']' + os.linesep)
        file.close()
        rs = trainer.predict('infer', test_dataset, collate_fn, batch_size, i, args.output_path)
        file = codecs.open(result_path / f'{i}.test', mode='w', encoding='utf-8')
        for data, output in rs:
            scores, index = output
            label = data['item_tgt']
            for j in range(label.size(0)):
                file.write('[' + ','.join([str(id) for id in index[j, :50].tolist()]) + ']|[' + ','.join([str(id) for id in label[j].tolist()]) + ']' + os.linesep)
        file.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-d', '--data_path', type=str, required=False, default=REPEATNET_REPO_PATH / 'datasets' / 'demo', help="Data Path")
    parser.add_argument('-o', '--output_path', type=str, required=False, default=Path.cwd() / 'output', help="Output Path")
    parser.add_argument('-m', '--mode', type=str, required=True, help="RepeatNet Mode (options: train, infer)")
    parser.add_argument('-lr', '--local-rank', '--local_rank', required=False, type=int, help="PyTorch Local Rank")
    parser.add_argument('-s', '--rng_seed', required=False, type=int, default=None, help="RNG Seed")
    args = parser.parse_args()

    if not isinstance(args.data_path, Path):
        args.data_path = Path(args.data_path)
    if not args.data_path.is_dir():
        raise ValueError(f"Data directory not found: {args.data_path}")

    if not isinstance(args.output_path, Path):
        args.output_path = Path(args.output_path)
    args.output_path.mkdir(exist_ok=True)

    if torch.cuda.is_available():
        torch.distributed.init_process_group(backend='NCCL', init_method='env://')

    cudnn.enabled = True
    cudnn.benchmark = True
    cudnn.deterministic = True
    print(f'PyTorch Version: {torch.__version__}')
    print(f'CUDA Version: {torch.version.cuda}')
    print(f'CUDNN Version: {cudnn.version()}')
    init_seed(args.rng_seed)

    if args.mode=='infer':
        infer(args)
    elif args.mode=='train':
        train(args)
    else:
        raise ValueError(f"Invalid mode ({args.mode}). Options: train, infer")
