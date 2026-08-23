# Data

Each dataset lives in its own subdirectory and must contain exactly one
file, `interactions.txt`, with one interaction per line, tab-separated,
no header:

```text
<user_id>\t<item_id>\t<behavior>\t<timestamp>
```

Example:

```text
10001	5500127	click	1520612345
10001	5500127	cart	1520612630
10001	8829111	click	1520613890
10001	5500127	buy	1520614512
10002	1173712	click	1520614801
```

Conventions:

- `user_id` / `item_id`: arbitrary strings; they are re-indexed from 0
  internally, so no pre-mapping is required.
- `behavior`: arbitrary string. Typical multi-behavior chains are
  `click -> cart -> fav -> buy` (Tmall/Beibei/JData) or
  `pageview -> basket -> purchase` (RetailRocket, Taobao). The behavior
  to optimize is selected at run time via `--target`.
- `timestamp`: integer or float, non-decreasing within each user's
  sequence after sorting.

Datasets are not redistributed with this archive. After preparing a
copy, validate it with:

```bash
python tools/verify_data.py data/<dataset>/interactions.txt --target buy
