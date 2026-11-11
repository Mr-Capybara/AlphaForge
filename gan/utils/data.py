import os
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import torch

from alphagen_qlib.stock_data import StockData


def load_smoke_data(instruments, train_end_year, device, include_validation=False, *, qlib_dir=None):
    start = f'{train_end_year}-01-01'
    end = f'{train_end_year + int(include_validation)}-12-31'
    return StockData(instruments, start, end, raw=True, device=torch.device(device),
                     qlib_path=qlib_dir or os.environ['ALPHAFORGE_QLIB_DIR'], label_horizon=21)


def get_data_by_year(
    train_start = 2010,train_end=2019,valid_year=2020,test_year =2021,
    instruments=None, target=None,freq=None, *, qlib_dir=None, device="cuda:0",
                    ):
    qlib_dir = qlib_dir or os.environ.get('ALPHAFORGE_QLIB_DIR')
    if not qlib_dir:
        raise ValueError('Set ALPHAFORGE_QLIB_DIR or pass --qlib_dir')
    provider = Path(qlib_dir).expanduser().resolve()
    calendar = provider / 'calendars' / f'{freq}.txt'
    if not calendar.is_file():
        raise ValueError(f'Qlib calendar does not exist: {calendar}')
    device = torch.device(device)
    manifest = provider / 'snapshot.json'
    cache_key = sha256(f'{provider}|{device}'.encode())
    if manifest.is_file():
        cache_key.update(manifest.read_bytes())
    from gan.utils import load_pickle, save_pickle

    train_start, train_end = f'{train_start}-01-01', f'{train_end}-12-31'
    valid_start, valid_end = f'{valid_year}-01-01', f'{valid_year}-12-31'
    test_start, test_end = f'{test_year}-01-01', f'{test_year}-12-31'
    valid_head_start = f'{valid_year-2}-01-01'
    test_head_start = f'{test_year-2}-01-01'

    if os.environ.get('ALPHAX_PROTOCOL') == 'plan8-v1':
        # No test data or persistent GPU pickles during mining/validation.
        data = StockData(instruments, train_start, train_end, qlib_path=str(provider), device=device, label_horizon=20)
        data_valid = StockData(instruments, valid_start, valid_end, qlib_path=str(provider), device=device, label_horizon=20)
        return None, data, data_valid, None, None, None, 'plan8'

    label = str(target).replace('/', '_').replace(' ', '')
    name = f'{instruments}_pkl_{label}_{freq}_{train_start}_{train_end}_{valid_start}_{valid_end}_{test_start}_{test_end}'
    cache = Path('pkl') / f'{name}_{cache_key.hexdigest()[:16]}'

    def load_split(filename, start, end):
        path = cache / filename
        try:
            return load_pickle(path)
        except FileNotFoundError:
            data = StockData(instruments, start, end, raw=True, qlib_path=str(provider), freq=freq, device=device)
            cache.mkdir(parents=True, exist_ok=True)
            temporary = cache / f'{filename}.{uuid4().hex}.tmp'
            try:
                save_pickle(data, temporary)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            return data

    data = load_split('data.pkl', train_start, train_end)
    data_valid = load_split('data_valid.pkl', valid_start, valid_end)
    data_valid_withhead = load_split('data_valid_withhead.pkl', valid_head_start, valid_end)
    data_test = load_split('data_test.pkl', test_start, test_end)
    data_test_withhead = load_split('data_test_withhead.pkl', test_head_start, test_end)
    data_all = load_split('data_all.pkl', train_start, test_end)
    return data_all, data, data_valid, data_valid_withhead, data_test, data_test_withhead, name
