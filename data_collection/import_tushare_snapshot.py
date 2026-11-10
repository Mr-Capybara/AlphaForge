"""Export an AlphaForge raw-price Qlib provider from the frozen Tushare cache."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

import pandas as pd

from .qlib_dump_bin import DumpDataAll


def import_snapshot(snapshot: Path, raw: Path, output: Path):
    manifest_bytes = (snapshot / 'snapshot.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    if output.exists():
        raise FileExistsError(output)
    membership = snapshot / 'instruments' / 'csi300.txt'
    if sha256(membership.read_bytes()).hexdigest() != manifest['csi300_sha256']:
        raise ValueError('The constituent file differs from the frozen Tushare manifest')
    codes = sorted({line.split('\t')[0] for line in membership.read_text().splitlines()})
    aliases = manifest['historical_aliases']
    work = output.with_name(output.name + '.work')
    csv_dir = work / 'csv'
    csv_dir.mkdir(parents=True, exist_ok=True)
    for code in codes:
        symbol = aliases.get(code, f'{code[2:]}.{code[:2]}')
        source = raw / f'daily-{symbol}.csv'
        if sha256(source.read_bytes()).hexdigest() != manifest['raw_sha256'][source.name]:
            raise ValueError(f'Raw data do not match the frozen manifest: {symbol}')
        bars = pd.read_csv(source, dtype={'trade_date': str})
        if bars.empty or bars.duplicated('trade_date').any():
            raise ValueError(f'Missing or duplicate Tushare bars: {symbol}')
        bars['date'] = pd.to_datetime(bars.trade_date, format='%Y%m%d')
        bars['volume'] = bars.vol * 100
        bars['vwap'] = bars.amount * 1000 / bars.volume.where(bars.volume > 0)
        bars['factor'] = 1.0  # These prices and volumes already use raw units.
        columns = ['date', 'open', 'close', 'high', 'low', 'volume', 'vwap', 'factor']
        bars.sort_values('date')[columns].to_csv(csv_dir / f'{code}.csv', index=False)

    provider = work / 'qlib'
    DumpDataAll(csv_path=str(csv_dir), qlib_dir=str(provider), max_workers=2, exclude_fields='date').dump()
    calendar = snapshot / 'calendars' / 'day.txt'
    dumped = provider / 'calendars' / 'day.txt'
    if dumped.read_text().splitlines() != calendar.read_text().splitlines():
        raise ValueError('The exported calendar differs from the frozen Tushare snapshot')
    copyfile(calendar, dumped.with_name('day_future.txt'))
    copyfile(membership, provider / 'instruments' / 'csi300.txt')
    receipt = {
        'source_manifest_sha256': sha256(manifest_bytes).hexdigest(),
        'membership_sha256': manifest['csi300_sha256'], 'instruments': len(codes),
        'price_basis': 'Tushare unadjusted OHLC/VWAP, volume in shares, Qlib factor fixed at 1',
    }
    (provider / 'snapshot.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    provider.rename(output)
    print(json.dumps(receipt, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import_snapshot(args.snapshot, args.raw, args.output)


if __name__ == '__main__':
    main()
