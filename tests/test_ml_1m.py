from __future__ import annotations

import zipfile
from typing import TYPE_CHECKING

import polars as pl
import pytest

from xfmr_rec import ml_1m

if TYPE_CHECKING:
    import pathlib

MOVIES = "1::Toy Story (1995)::Animation|Comedy\n2::Jumanji (1995)::Adventure\n"
USERS = "1::F::1::10::48067\n2::M::56::16::70072\n"
# user 1 has 5 events (ts 1..5), user 2 has 5 events (ts 1..5)
RATINGS = "".join(
    f"{u}::{m}::{3 + (t % 3)}::{t}\n"
    for u in (1, 2)
    for t, m in enumerate([1, 2, 1, 2, 1], start=1)
)


@pytest.fixture
def src_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    d = tmp_path / "ml-1m"
    d.mkdir()
    (d / "movies.dat").write_text(MOVIES, encoding="iso-8859-1")
    (d / "users.dat").write_text(USERS)
    (d / "ratings.dat").write_text(RATINGS)
    return tmp_path


def test_unpack_data(src_dir: pathlib.Path, tmp_path: pathlib.Path) -> None:
    archive = tmp_path / "out" / "ml-1m.zip"
    archive.parent.mkdir()
    with zipfile.ZipFile(archive, "w") as zf:
        for f in (src_dir / "ml-1m").iterdir():
            zf.write(f, f"ml-1m/{f.name}")
    assert sorted(ml_1m.unpack_data(archive)) == [
        "movies.dat",
        "ratings.dat",
        "users.dat",
    ]


def test_download_data_skips_existing(tmp_path: pathlib.Path) -> None:
    dest = tmp_path / "ml-1m.zip"
    dest.write_bytes(b"cached")
    # no network: an existing file must short-circuit the download
    assert ml_1m.download_data("http://invalid.test/ml-1m.zip", str(tmp_path)) == dest
    assert dest.read_bytes() == b"cached"


def test_load_items(src_dir: pathlib.Path) -> None:
    items = ml_1m.load_items(str(src_dir)).collect()
    assert items.columns == ["id", "title", "genres", "text"]
    assert items["genres"][0].to_list() == ["Animation", "Comedy"]
    assert items["text"][1] == '{"title":"Jumanji (1995)","genres":["Adventure"]}'


def test_load_users(src_dir: pathlib.Path) -> None:
    users = ml_1m.load_users(str(src_dir)).collect()
    assert users.columns == ["id", "gender", "age", "occupation", "zipcode", "text"]
    assert users["age"].to_list() == [1, 56]
    assert users["zipcode"][0] == "48067"


def test_load_events(src_dir: pathlib.Path) -> None:
    events = ml_1m.load_events(str(src_dir)).collect()
    assert events.height == 10
    assert {"user_id", "item_id", "event_value", "event_datetime", "label"} <= set(
        events.columns
    )
    assert events["event_name"].unique().to_list() == ["rating"]
    assert events["label"].all()


def test_train_test_split(src_dir: pathlib.Path) -> None:
    events = ml_1m.load_events(str(src_dir))
    out = ml_1m.train_test_split(events).collect()
    assert out.height == 10
    # exactly one of train/val/test per row
    assert (
        out.select(
            n=pl.col("is_train").cast(pl.Int8)
            + pl.col("is_val").cast(pl.Int8)
            + pl.col("is_test").cast(pl.Int8)
        )["n"]
        == 1
    ).all()
    # earliest 80% (4 of 5) per user are train
    for _, g in out.group_by("user_id"):
        assert g.sort("event_datetime")["is_train"].to_list() == [True] * 4 + [False]
    assert out["is_predict"].all()


def test_prepare_movielens(src_dir: pathlib.Path) -> None:
    events = ml_1m.prepare_movielens(str(src_dir)).collect()
    assert {"item_text", "user_text", "is_train"} <= set(events.columns)

    items = pl.read_parquet(src_dir / "ml-1m" / "items.parquet")
    assert items.height == 2
    assert items["is_train"].all()

    users = pl.read_parquet(src_dir / "ml-1m" / "users.parquet")
    assert users.height == 2
    assert len(users["history"][0]["item_id"]) == 4
    assert len(users["target"][0]["item_id"]) == 1

    # second call reuses the existing parquet files
    assert ml_1m.prepare_movielens(str(src_dir)).collect().equals(events)
