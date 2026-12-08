import unittest
from unittest.mock import patch

from train_transfer import StationBook, fastest_transfer, train_index


def trip(number, *stops):
    return [dict(station_name=name, start_time=dep, arrive_time=arr,
                 station_train_code=number, arrive_day_diff=day)
            for name, arr, dep, day in stops]


def stop(name, time, day='0'):
    return name, time, time, day


class TransferTests(unittest.TestCase):
    def search(self, schedules, **kwargs):
        return fastest_transfer(schedules, {'起点'}, {'终点', '终点南'}, **kwargs)

    def test_exact_station_and_ten_minute_minimum(self):
        schedules = {
            'a': trip('G1', stop('起点', '08:00'), stop('中转东', '09:00')),
            'b': trip('G2', stop('中转东', '09:09'), stop('终点', '10:00')),
            'c': trip('G3', stop('中转西', '09:10'), stop('终点', '10:05')),
            'd': trip('G4', stop('中转东', '09:10'), stop('终点南', '10:15')),
        }
        pair, counts = self.search(schedules)
        self.assertEqual(tuple(x.number for x in pair), ('G1', 'G4'))
        self.assertEqual(counts, {'中转东': 1})
        self.assertEqual(self.search(schedules, min_wait=11), (None, {}))

    def test_total_duration_not_earliest_arrival(self):
        schedules = {
            'a': trip('G1', stop('起点', '06:00'), stop('中转东', '09:00')),
            'b': trip('G2', stop('起点', '08:00'), stop('中转东', '09:10')),
            'c': trip('G3', stop('中转东', '09:15'), stop('终点', '10:00')),
            'd': trip('G4', stop('中转东', '09:30'), stop('终点', '10:30')),
        }
        pair, counts = self.search(schedules)
        self.assertEqual(tuple(x.number for x in pair), ('G2', 'G4'))
        self.assertEqual(counts, {'中转东': 3})
        pair, _ = self.search(schedules, max_wait=15)
        self.assertEqual(tuple(x.number for x in pair), ('G1', 'G3'))

    def test_no_same_train_or_overnight_and_no_duplicate_rows(self):
        schedules = {
            'a': trip('G1', stop('起点', '08:00'), ('中转东', '09:00', '09:20', '0'), stop('终点', '10:00')),
            'b': trip('G2', stop('中转东', '09:20'), stop('终点', '10:00')),
            'b2': trip('G2', stop('中转东', '09:20'), stop('终点', '10:00')),
            'c': trip('D1', stop('中转东', '09:30'), stop('终点', '09:45', '1')),
        }
        pair, counts = self.search(schedules)
        self.assertEqual(tuple(x.number for x in pair), ('G1', 'G2'))
        self.assertEqual(counts, {'中转东': 1})

    def test_station_book(self):
        book = StationBook('@bji|北京|BJP|beijing|bj|1|0357|北京'
                           '@bjn|北京南|VNP|beijingnan|bjn|2|0357|北京'
                           '@ran|瑞安|RAH|ruian|ra|3|0920|温州')
        for key in ('北京', 'beijing', 'bj'):
            self.assertEqual(book.resolve(key), {'北京', '北京南'})
        for key in ('北京站', 'BJP'):
            self.assertEqual(book.resolve(key), {'北京'})
        self.assertEqual(book.resolve('rah'), {'瑞安'})

    def test_index_splits_capped_prefix(self):
        def row(number):
            return {'station_train_code': number, 'train_no': number}

        def fake(_url, *, keyword, date):
            if keyword == 'G1':
                return [row('G1')] * 200
            if keyword == 'G12':
                return [row('G12'), row('G120'), row('G212')]
            return []

        with patch('train_transfer.checked_data', side_effect=fake):
            self.assertEqual(set(train_index('2026-12-20', 2)), {'G1', 'G12', 'G120'})


if __name__ == '__main__':
    unittest.main()
