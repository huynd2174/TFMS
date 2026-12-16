"""Exercise the exact notebook definitions and the repository's actual CSVs."""
import tempfile
import unittest
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
BOOK = nbformat.read(ROOT / 'notebooks/00_complete_analysis.ipynb', as_version=4)
nbformat.validate(BOOK)
for cell in BOOK.cells:
    if {'setup', 'loader', 'benchmark', 'sequence', 'sentiment'}.intersection(cell.metadata.get('tags', [])):
        exec(cell.source, globals())


class MarketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = {s: read_symbol(locate(ROOT) / f'{s}.csv') for s in SYMBOLS}
        cls.data = align(cls.frames)['AAPL']
        cls.price = cls.data['Adj Close']
        cls.samples = make_samples(cls.price, cls.data.Volume)
        cls.pred = walk_forward('AAPL', cls.samples)

    def test_bad_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.csv'
            for invalid in ['2024-01-01,100,1', '2024-01-02,0,1', '2024-01-02,,2']:
                path.write_text('Date,Adj Close,Volume\n2024-01-01,100,1\n' + invalid)
                with self.assertRaises(ValueError):
                    read_symbol(path)

    def test_misalignment(self):
        with self.assertRaisesRegex(ValueError, 'Mismatched'):
            align(dict(self.frames, AAPL=self.data.drop(self.data.index[50])))

    def test_future_changes_cannot_alter_features(self):
        cut = self.price.index[100]
        altered = self.price.copy()
        altered.loc[altered.index > cut] *= 2
        changed = make_samples(altered, self.data.Volume)
        pd.testing.assert_frame_equal(changed.loc[:cut, FEATURES], self.samples.loc[:cut, FEATURES])
        self.assertNotEqual(changed.loc[cut, 'actual'], self.samples.loc[cut, 'actual'])

    def test_next_session(self):
        for date, row in self.samples.iterrows():
            nxt = self.price.index[self.price.index.get_loc(date) + 1]
            self.assertEqual(row.target_date, nxt)
            self.assertAlmostEqual(row.actual, self.price.loc[nxt] / self.price.loc[date] - 1)

    def test_forecast_boundaries(self):
        self.assertTrue(self.pred.target_date.is_unique)
        self.assertEqual(self.pred.target_date.tolist(), self.price.index[-252:].tolist())
        self.assertEqual(self.pred.groupby('fold').size().tolist(), [63] * 4)
        for _, block in self.pred.groupby('fold'):
            train = self.samples[self.samples.target_date < block.as_of.min()]
            self.assertTrue((block.train_target_end == train.target_date.max()).all())
            np.testing.assert_allclose(block.Mean, train.actual.mean())
            self.assertTrue((block.Zero == 0).all())

    def test_training_scaler_and_causal_window(self):
        train = self.samples.iloc[:-253]
        test = self.samples.iloc[-252:-189]
        x, y, valid, scaler = sequence_split(self.price, train, test)
        self.assertEqual(x.shape, (len(train), 20, 1))
        self.assertEqual(y.shape, (len(train), 1))
        changed = self.price.copy()
        changed.loc[changed.index > test.index[0]] *= 2
        x2, y2, valid2, scaler2 = sequence_split(changed, train, test)
        np.testing.assert_allclose(x, x2)
        np.testing.assert_allclose(y, y2)
        np.testing.assert_allclose(scaler.mean_, scaler2.mean_)
        np.testing.assert_allclose(valid[0], valid2[0])
        self.assertFalse(np.array_equal(valid[1], valid2[1]))

    def test_sentiment_timezone_filter_and_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            csv = Path(directory) / 'headlines.csv'
            csv.write_text('symbol,published_at,title\n'
                           'MSFT,2021-01-01T01:00:00+02:00,Great\n'
                           'MSFT,2021-01-01T01:00:00+02:00,Great\n'
                           'MSFT,2021-01-02T00:00:00Z,Terrible\n'
                           'AAPL,2021-01-01T00:00:00Z,Great\n')
            headlines = msft_news(csv)
            self.assertEqual(headlines.label.tolist(), ['positive', 'negative'])
            self.assertEqual(str(headlines.utc_day.iloc[0]), '2020-12-31')
            csv.write_text('symbol,published_at,title\nMSFT,2021-01-01T12:00:00,Great\n')
            with self.assertRaisesRegex(ValueError, 'timezone'):
                msft_news(csv)

    def test_basis_points(self):
        data = pd.DataFrame(dict(actual=[.03, -.04], Zero=[0,0], Mean=[.03,-.04], Forest=[0,0]))
        metrics = score(data, [])
        self.assertEqual(metrics.loc['Zero', 'mae_bp'], 350)
        self.assertAlmostEqual(metrics.loc['Zero', 'rmse_bp'], np.sqrt(125000))
        self.assertEqual(metrics.loc['Mean', 'mae_bp'], 0)


if __name__ == '__main__':
    unittest.main()
