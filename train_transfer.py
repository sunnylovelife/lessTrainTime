#!/usr/bin/env python3
"""Find the fastest one-change rail itinerary from dated 12306 timetables."""
import argparse
from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import re

OFFICIAL = 'https://kyfw.12306.cn/otn/'
INDEX = 'https://search.12306.cn/search/v1/train/search'
CACHE = Path(__file__).resolve().parent / '.rail-transfer-cache' / 'timetables.sqlite3'
CHINA = timezone(timedelta(hours=8))


def request(url, **params):
    if params:
        url += '?' + urlencode(params)
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={'User-Agent': 'rail-transfer/1.0'}), timeout=12) as response:
                return response.read().decode('utf-8-sig')
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def checked_data(url, **params):
    reply = json.loads(request(url, **params))
    if reply.get('status') is not True or 'data' not in reply:
        raise ValueError(f'12306 未返回有效数据：{url}')
    return reply['data']


class StationBook:
    def __init__(self, text):
        self.names = set()
        self.codes = {}
        self.aliases = defaultdict(set)
        self.cities = defaultdict(set)
        for record in text.split('@')[1:]:
            parts = record.split('|')
            if len(parts) < 8 or not re.fullmatch('[A-Z]{3}', parts[2]):
                continue
            _, name, code, pinyin, short, _, _, city = parts[:8]
            self.names.add(name)
            self.codes[code] = name
            for key in (pinyin, short):
                if key:
                    self.aliases[key.casefold()].add(name)
            if city:
                self.cities[city].add(name)
        if not self.codes:
            raise ValueError('12306 车站字典为空')

    def resolve(self, key):
        key = key.strip()
        exact = key.endswith('站') and key[:-1] in self.names
        if exact:
            return {key[:-1]}
        if key.upper() in self.codes:
            return {self.codes[key.upper()]}
        if key in self.cities:
            return self.cities[key]
        if key in self.names:
            return {key}
        hits = self.aliases.get(key.casefold(), set())
        if len(hits) == 1:
            name = next(iter(hits))
            return self.cities.get(name, hits)
        if hits:
            raise ValueError(f'地名代码 {key} 有歧义：{"、".join(sorted(hits))}；请使用站名或三字站码')
        raise ValueError(f'不认识地名或站码：{key}')


def train_index(day, workers):
    pending = [letter + digit for letter in 'GDC' for digit in '0123456789']
    trains = {}

    def search(prefix):
        rows = checked_data(INDEX, keyword=prefix, date=day.replace('-', ''))
        if not isinstance(rows, list):
            raise ValueError('12306 车次索引格式错误')
        return prefix, rows

    with ThreadPoolExecutor(max_workers=workers) as pool:
        while pending:
            next_prefixes = []
            for prefix, rows in pool.map(search, pending):
                for row in rows:
                    if row['station_train_code'].startswith(prefix):
                        trains[row['train_no']] = row
                if len(rows) >= 200:
                    if len(prefix) >= 5:
                        raise ValueError(f'12306 车次索引 {prefix} 达到返回上限，无法保证查全')
                    next_prefixes.extend(prefix + digit for digit in '0123456789')
            pending = next_prefixes
    if not trains:
        raise ValueError('12306 车次索引为空；请检查日期或稍后重试')
    return trains


def load_timetable(day, workers, cache_path, train_numbers=None, refresh=False):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(cache_path) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS cache (day TEXT, key TEXT, data TEXT, PRIMARY KEY (day,key))')
        cached = ({} if refresh else dict(conn.execute('SELECT key,data FROM cache WHERE day=?', (day,))))

        def put(key, value):
            conn.execute('INSERT OR REPLACE INTO cache VALUES (?,?,?)', (day, key, json.dumps(value, ensure_ascii=False)))

        if train_numbers is None:
            if '@index' in cached:
                ids = json.loads(cached['@index'])
            else:
                print('正在查询 12306 当日 G/D/C 车次索引…', file=sys.stderr)
                ids = sorted(train_index(day, workers))
                put('@index', ids)
                conn.commit()
        else:
            ids = sorted(set(train_numbers))
        pending = [key for key in ids if key not in cached]
        result = {key: json.loads(cached[key]) for key in ids if key in cached}
        if not pending:
            return result, []
        print(f'候选 {len(ids):,} 个，已缓存 {len(result):,} 个，待拉取 {len(pending):,} 个。', file=sys.stderr)

        def fetch(key):
            try:
                rows = checked_data(OFFICIAL + 'queryTrainInfo/query', **{
                    'leftTicketDTO.train_no': key, 'leftTicketDTO.train_date': day,
                })['data']
                if not isinstance(rows, list) or len(rows) < 2:
                    raise ValueError('未返回逐站时刻')
                # Validate before caching; a partial/error response must not become a cache hit.
                for row in rows:
                    _ = (row['station_name'], row['start_time'], row['arrive_time'], row['arrive_day_diff'])
                return key, rows, None
            except (OSError, ValueError, KeyError, TypeError) as exc:
                return key, None, str(exc)

        failures = []
        # Submit in bounded batches, checkpoint frequently, and avoid an unbounded request queue.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for offset in range(0, len(pending), 100):
                batch = pending[offset:offset + 100]
                for key, rows, error in pool.map(fetch, batch):
                    if rows is None:
                        failures.append((key, error))
                    else:
                        put(key, rows)
                        result[key] = rows
                conn.commit()
                done = offset + len(batch)
                if done % 500 == 0 or done == len(pending):
                    print(f'逐站时刻进度：{done:,}/{len(pending):,}，失败 {len(failures):,}', file=sys.stderr)
        return result, failures


def minutes(clock):
    if not re.fullmatch(r'(?:[01]\d|2[0-3]):[0-5]\d', clock):
        return None
    hour, minute = map(int, clock.split(':'))
    return hour * 60 + minute


def clock(value):
    return f'{value // 60:02d}:{value % 60:02d}'


@dataclass(frozen=True)
class Leg:
    train_id: str
    number: str
    origin: str
    destination: str
    departure: int
    arrival: int

    @property
    def identity(self):
        return self.number, self.origin, self.destination, self.departure, self.arrival


def fastest_transfer(schedules, origins, destinations, min_wait=10, max_wait=None):
    inbound, outbound = defaultdict(set), defaultdict(set)
    excluded = origins | destinations
    for train_id, rows in schedules.items():
        if not rows:
            continue
        default_number = rows[0].get('station_train_code') or train_id
        for i, start in enumerate(rows[:-1]):
            if str(start.get('arrive_day_diff', 0)) != '0':
                continue
            s = start['station_name']
            dep = minutes(start['start_time'])
            if dep is None:
                continue
            for end in rows[i+1:]:
                if str(end.get('arrive_day_diff', 0)) != '0':
                    continue
                e = end['station_name']
                arr = minutes(end['arrive_time'])
                if arr is None or arr < dep:
                    continue
                if (s in origins and e not in excluded) or (s not in excluded and e in destinations):
                    leg = Leg(train_id, start.get('station_train_code') or default_number, s, e, dep, arr)
                    (inbound[e] if s in origins else outbound[s]).add(leg)
    counts = {}
    best = None
    for station in sorted(inbound.keys() & outbound.keys()):
        second_legs = sorted(outbound[station], key=lambda x: (x.departure, x.identity, x.train_id))
        times = [x.departure for x in second_legs]
        seen = set()
        for first in sorted(inbound[station], key=lambda x: (x.identity, x.train_id)):
            for i in range(bisect_left(times, first.arrival + min_wait), len(second_legs)):
                second = second_legs[i]
                wait = second.departure - first.arrival
                if max_wait is not None and wait > max_wait:
                    break
                if first.train_id == second.train_id or first.number == second.number:
                    continue
                pair = first.identity, second.identity
                if pair in seen:
                    continue
                seen.add(pair)
                rank = (second.arrival - first.departure, second.arrival, pair)
                if best is None or rank < best[0]:
                    best = (rank, first, second)
        if seen:
            counts[station] = len(seen)
    return (best[1:] if best else None), counts


def second_class(leg, schedules, day):
    rows = schedules[leg.train_id]
    for i, start in enumerate(rows[:-1]):
        if start['station_name'] != leg.origin or minutes(start['start_time']) != leg.departure:
            continue
        for end in rows[i+1:]:
            if end['station_name'] == leg.destination and minutes(end['arrive_time']) == leg.arrival:
                try:
                    result = checked_data(OFFICIAL + 'leftTicket/queryTicketPrice', train_no=leg.train_id,
                                          from_station_no=start['station_no'], to_station_no=end['station_no'],
                                          seat_types='O', train_date=day)
                    return result.get('O') or '未查到'
                except (KeyError, OSError, ValueError, TypeError, AttributeError):
                    return '未查到'
    return '未查到'


def main(argv=None):
    today = datetime.now(CHINA).date()
    parser = argparse.ArgumentParser(description='查询总耗时最短的一次同站换乘（12306 G/D/C 当日时刻）')
    parser.add_argument('origin', help='出发城市、具体站名、拼音或 12306 三字站码')
    parser.add_argument('destination', help='到达城市、具体站名、拼音或 12306 三字站码')
    parser.add_argument('--date', type=date.fromisoformat, default=today + timedelta(days=1), help='乘车日期 YYYY-MM-DD，默认北京时间明天')
    parser.add_argument('--min-transfer', type=int, default=10, help='最少换乘分钟，默认 10')
    parser.add_argument('--max-transfer', type=int, help='最长换乘分钟，默认不限')
    parser.add_argument('--station-counts', action='store_true', help='显示各站符合条件的组合数')
    parser.add_argument('--refresh', action='store_true', help='忽略同日期缓存，重拉时刻')
    parser.add_argument('--cache', type=Path, default=CACHE, help='SQLite 缓存路径')
    parser.add_argument('--workers', type=int, default=6, choices=range(1, 9), metavar='1..8', help='同时查询的连接数')
    parser.add_argument('--train-id', action='append', help='仅扫描显式给出的 12306 内部车次 ID（可重复；非全量）')
    args = parser.parse_args(argv)
    if not today <= args.date <= today + timedelta(days=14):
        parser.error('日期需在北京时间今天至未来 14 天之间（12306 预售窗口）')
    if args.min_transfer < 0 or args.max_transfer is not None and args.max_transfer < args.min_transfer:
        parser.error('换乘时间须为非负数，且上限不小于下限')
    day = args.date.isoformat()
    try:
        book = StationBook(request(OFFICIAL + 'resources/js/framework/station_name.js'))
        origins = book.resolve(args.origin)
        destinations = book.resolve(args.destination)
        if origins & destinations:
            parser.error('出发和到达范围重叠，请指定不同的车站或城市')
        schedules, failures = load_timetable(day, args.workers, args.cache, args.train_id, args.refresh)
        result, counts = fastest_transfer(schedules, origins, destinations, args.min_transfer, args.max_transfer)
    except (OSError, TypeError, ValueError, KeyError, sqlite3.Error) as exc:
        print(f'查询失败：{exc}', file=sys.stderr)
        return 2
    partial = bool(failures or args.train_id)
    print(f'{day}  {args.origin} → {args.destination}（一次同站换乘，至少 {args.min_transfer} 分钟）')
    if failures:
        key, reason = failures[0]
        print(f'警告：{len(failures)} 个时刻请求未成功（如 {key}: {reason}），下次会重试失败条目。', file=sys.stderr)
    if partial:
        print('查询范围不完整：以下结果只代表已加载的候选。')
    print(f'已加载 {len(schedules):,} 个车次；找到 {sum(counts.values()):,} 条组合，覆盖 {len(counts):,} 个换乘站。')
    if args.station_counts:
        for station, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            print(f'  {station}：{count:,}')
    if not result:
        print('本次候选中没有符合条件的行程。')
        return 1
    first, second = result
    duration = second.arrival - first.departure
    print(f'最短耗时：{duration // 60} 小时 {duration % 60:02d} 分')
    fares = []
    for i, leg in enumerate(result, 1):
        fare = second_class(leg, schedules, day)
        fares.append(fare)
        print(f'{i}. {leg.number}  {leg.origin} {clock(leg.departure)} → {leg.destination} {clock(leg.arrival)}  二等座 {fare}')
    if all(re.fullmatch(r'¥\d+(?:\.\d+)?', fare) for fare in fares):
        from decimal import Decimal
        print(f'二等座合计 ¥{sum(Decimal(fare[1:]) for fare in fares):.2f}')
    print(f'换乘：{first.destination}，{second.departure - first.arrival} 分钟；未查询余票。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
