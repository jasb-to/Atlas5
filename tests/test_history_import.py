import zipfile

from atlas5.history_import import find_archive_member, import_archive


def test_archive_member_lookup_handles_legacy_root_directory():
    names = ["MANIFEST.json", "Kraken_OHLCVT/XBTUSD_240.csv",
             "Kraken_OHLCVT/XBTUSD_1440.csv"]
    assert find_archive_member(names, "XBT/USD", 240) == "Kraken_OHLCVT/XBTUSD_240.csv"


def test_import_archive_streams_selected_csv_and_keeps_vwap_null(tmp_path):
    archive_path = tmp_path / "sample.zip"
    row = "1700000000,100,110,95,105,12.5,42\n"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("XBTUSD_60.csv", row)
        archive.writestr("XBTUSD_240.csv", row)
        archive.writestr("XBTUSD_1440.csv", row)

    class FakeDB:
        def __init__(self):
            self.candles = []
            self.runs = []

        def upsert_archive_candles(self, candles):
            self.candles.extend(candles)
            return len(candles)

        def insert_run(self, row):
            self.runs.append(row)

    db = FakeDB()
    totals = import_archive(str(archive_path), db, pairs=("XBT/USD",))
    assert totals == {"XBT/USD/60": 1, "XBT/USD/240": 1, "XBT/USD/1440": 1}
    assert len(db.candles) == 3
    assert all(candle.vwap is None for candle in db.candles)
    assert db.runs[0]["status"] == "success"
