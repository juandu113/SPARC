#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import sys
from collections import Counter, defaultdict


def main():
    p = argparse.ArgumentParser()
    p.add_argument('path')
    p.add_argument('--target', default=None)
    args = p.parse_args()

    try:
        f = open(args.path, encoding='utf-8')
    except OSError as e:
        print(f'[Error] cannot open {args.path}: {e}')
        sys.exit(1)

    n_rows = 0
    bad_rows = 0
    bad_ts = 0
    behs = Counter()
    users = set()
    items = set()
    per_user = defaultdict(Counter)
    pairs = Counter()

    for ln, line in enumerate(f, 1):
        line = line.rstrip('\n').rstrip('\r')
        if not line:
            continue
        cols = line.split('\t')
        if len(cols) != 4:
            bad_rows += 1
            if bad_rows <= 5:
                print(f'[Error] line {ln}: expected 4 tab-separated '
                      f'columns, got {len(cols)}')
            continue
        u, i, b, t = cols
        n_rows += 1
        users.add(u)
        items.add(i)
        behs[b] += 1
        per_user[u][b] += 1
        pairs[(u, i)] += 1
        try:
            float(t)
        except ValueError:
            bad_ts += 1
    f.close()

    if n_rows == 0:
        print('[Error] no valid interactions found')
        sys.exit(1)

    revisits = sum(c - 1 for c in pairs.values() if c > 1)

    print('=' * 62)
    print(f'File           : {args.path}')
    print(f'Interactions   : {n_rows}')
    print(f'Users          : {len(users)}')
    print(f'Items          : {len(items)}')
    print(f'Sparsity       : '
          f'{1.0 - n_rows / (len(users) * len(items)):.6f}')
    print(f'Revisit events : {revisits} '
          f'({revisits / n_rows * 100:.2f}% of interactions)')
    if bad_rows:
        print(f'[Warn] malformed rows : {bad_rows}')
    if bad_ts:
        print(f'[Warn] non-numeric timestamps : {bad_ts}')

    print('-' * 62)
    print(f'{"behavior":<16}{"count":>12}{"ratio":>10}   #users')
    for b, c in behs.most_common():
        nu = sum(1 for u in per_user if per_user[u][b] > 0)
        print(f'{b:<16}{c:>12}{c / n_rows:>10.2%}   {nu}')

    if args.target:
        print('-' * 62)
        if args.target not in behs:
            print(f'[Error] target behavior "{args.target}" not found')
            sys.exit(1)
        cnt = Counter()
        for u, bc in per_user.items():
            n = bc[args.target]
            cnt['=1' if n == 1 else ('2-9' if n < 10 else '>=10')] += 1
        n_users = len(per_user)
        for k in ('=1', '2-9', '>=10'):
            print(f'target/users with {k} {args.target} events: '
                  f'{cnt[k]} ({cnt[k] / n_users:.2%})')
        heavy = sum(v for k, v in cnt.items() if k != '=1')
        print(f'[Hint] users with >=2 target events (usable for '
              f'last-block split): {heavy} ({heavy / n_users:.2%})')
    print('=' * 62)


if __name__ == '__main__':
    main()
